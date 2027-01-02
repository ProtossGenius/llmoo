#include "wgpu_backend.hpp"
#include "wgpu_shaders.hpp"
#include "llmoo/io/model_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <random>
#include <sstream>
#include <unordered_map>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

namespace llmoo {

namespace {

using wgpu_hal::BufferBinding;
using wgpu_hal::BufferHandle;
using wgpu_hal::PipelineHandle;
using wgpu_hal::WgpuHal;

inline uint32_t div_ceil_u32(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

inline uint32_t grid_1d_256(uint32_t n, uint32_t max_wg = 65535u) noexcept {
    if (n == 0u) return 0u;
    return std::min(div_ceil_u32(n, 256u), max_wg);
}

inline size_t align_up_16(size_t n) noexcept {
    return (n + 15u) & ~size_t(15u);
}

inline uint16_t fp32_to_fp16(float f) noexcept {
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
    return static_cast<uint16_t>(sign | ((static_cast<uint32_t>(new_exp) << 10) + ((mant + 0x00001000u) >> 13)));
}

inline float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t       exp  = (h >> 10) & 0x1Fu;
    uint32_t       mant = h & 0x3FFu;
    uint32_t       bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

inline float bf16_to_fp32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

inline float rd_f16_le(const uint8_t* p) noexcept {
    const uint16_t v = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    return fp16_to_fp32(v);
}

inline void get_scale_min_k4_host(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

constexpr int8_t kValuesIq4NlHost[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

bool dequantize_host_to_f32(DType dtype, const uint8_t* raw, size_t numel, std::vector<float>& out) {
    out.resize(numel);
    if (numel == 0) return true;
    switch (dtype) {
        case DType::F32:
            std::memcpy(out.data(), raw, numel * sizeof(float));
            return true;
        case DType::F16: {
            for (size_t i = 0; i < numel; ++i) {
                out[i] = rd_f16_le(raw + i * 2);
            }
            return true;
        }
        case DType::BF16: {
            for (size_t i = 0; i < numel; ++i) {
                const uint16_t v = static_cast<uint16_t>(raw[i * 2]) |
                                   (static_cast<uint16_t>(raw[i * 2 + 1]) << 8);
                out[i] = bf16_to_fp32(v);
            }
            return true;
        }
        case DType::Q8_0: {
            const size_t n_blk = numel / 32;
            for (size_t b = 0; b < n_blk; ++b) {
                const uint8_t* bp = raw + b * 34;
                const float d = rd_f16_le(bp);
                const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
                for (size_t i = 0; i < 32; ++i) {
                    out[b * 32 + i] = d * static_cast<float>(qs[i]);
                }
            }
            return true;
        }
        case DType::Q4_0: {
            const size_t n_blk = numel / 32;
            for (size_t b = 0; b < n_blk; ++b) {
                const uint8_t* bp = raw + b * 18;
                const float d = rd_f16_le(bp);
                const uint8_t* qs = bp + 2;
                for (size_t j = 0; j < 16; ++j) {
                    out[b * 32 + j]      = d * static_cast<float>(static_cast<int>(qs[j] & 0xF) - 8);
                    out[b * 32 + j + 16] = d * static_cast<float>(static_cast<int>(qs[j] >> 4) - 8);
                }
            }
            return true;
        }
        case DType::Q4_1: {
            const size_t n_blk = numel / 32;
            for (size_t b = 0; b < n_blk; ++b) {
                const uint8_t* bp = raw + b * 20;
                const float d = rd_f16_le(bp);
                const float m = rd_f16_le(bp + 2);
                const uint8_t* qs = bp + 4;
                for (size_t j = 0; j < 16; ++j) {
                    out[b * 32 + j]      = d * static_cast<float>(qs[j] & 0xFu) + m;
                    out[b * 32 + j + 16] = d * static_cast<float>(qs[j] >> 4u) + m;
                }
            }
            return true;
        }
        case DType::Q5_0: {
            const size_t n_blk = numel / 32;
            for (size_t b = 0; b < n_blk; ++b) {
                const uint8_t* bp = raw + b * 22;
                const float d = rd_f16_le(bp);
                uint32_t qh = 0;
                std::memcpy(&qh, bp + 2, 4);
                const uint8_t* qs = bp + 6;
                for (size_t j = 0; j < 16; ++j) {
                    const uint32_t xh0 = ((qh >> j) & 1u) << 4u;
                    const uint32_t xh1 = ((qh >> (j + 16)) & 1u) << 4u;
                    const int q0 = static_cast<int>((qs[j] & 0xFu) | xh0) - 16;
                    const int q1 = static_cast<int>((qs[j] >> 4u) | xh1) - 16;
                    out[b * 32 + j]      = d * static_cast<float>(q0);
                    out[b * 32 + j + 16] = d * static_cast<float>(q1);
                }
            }
            return true;
        }
        case DType::Q5_1: {
            const size_t n_blk = numel / 32;
            for (size_t b = 0; b < n_blk; ++b) {
                const uint8_t* bp = raw + b * 24;
                const float d = rd_f16_le(bp);
                const float m = rd_f16_le(bp + 2);
                uint32_t qh = 0;
                std::memcpy(&qh, bp + 4, 4);
                const uint8_t* qs = bp + 8;
                for (size_t j = 0; j < 16; ++j) {
                    const uint32_t xh0 = ((qh >> j) & 1u) << 4u;
                    const uint32_t xh1 = ((qh >> (j + 16)) & 1u) << 4u;
                    const uint32_t q0 = (qs[j] & 0xFu) | xh0;
                    const uint32_t q1 = (qs[j] >> 4u) | xh1;
                    out[b * 32 + j]      = d * static_cast<float>(q0) + m;
                    out[b * 32 + j + 16] = d * static_cast<float>(q1) + m;
                }
            }
            return true;
        }
        case DType::Q4_K: {
            const size_t n_sb = numel / 256;
            for (size_t sb = 0; sb < n_sb; ++sb) {
                const uint8_t* bp = raw + sb * 144;
                const float d    = rd_f16_le(bp);
                const float dmin = rd_f16_le(bp + 2);
                const uint8_t* sc = bp + 4;
                const uint8_t* qs = bp + 16;
                for (int g = 0; g < 4; ++g) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4_host(2 * g + 0, sc, sc0, m0);
                    get_scale_min_k4_host(2 * g + 1, sc, sc1, m1);
                    const float d0 = d * sc0, min0 = dmin * m0;
                    const float d1 = d * sc1, min1 = dmin * m1;
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t q = qs[g * 32 + l];
                        out[sb * 256 + (2 * g + 0) * 32 + l] = d0 * static_cast<float>(q & 0xF) - min0;
                        out[sb * 256 + (2 * g + 1) * 32 + l] = d1 * static_cast<float>(q >> 4)  - min1;
                    }
                }
            }
            return true;
        }
        case DType::Q5_K: {
            const size_t n_sb = numel / 256;
            for (size_t sb = 0; sb < n_sb; ++sb) {
                const uint8_t* bp = raw + sb * 176;
                const float d    = rd_f16_le(bp);
                const float dmin = rd_f16_le(bp + 2);
                const uint8_t* sc = bp + 4;
                const uint8_t* qh = bp + 16;
                const uint8_t* qs = bp + 48;
                for (int g = 0; g < 4; ++g) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4_host(2 * g + 0, sc, sc0, m0);
                    get_scale_min_k4_host(2 * g + 1, sc, sc1, m1);
                    const float d0 = d * sc0, min0 = dmin * m0;
                    const float d1 = d * sc1, min1 = dmin * m1;
                    const uint8_t u1 = static_cast<uint8_t>(1u << (2 * g));
                    const uint8_t u2 = static_cast<uint8_t>(1u << (2 * g + 1));
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t q = qs[g * 32 + l];
                        const uint32_t q0 = static_cast<uint32_t>(q & 0xFu) + ((qh[l] & u1) ? 16u : 0u);
                        const uint32_t q1 = static_cast<uint32_t>(q >> 4u)  + ((qh[l] & u2) ? 16u : 0u);
                        out[sb * 256 + (2 * g + 0) * 32 + l] = d0 * static_cast<float>(q0) - min0;
                        out[sb * 256 + (2 * g + 1) * 32 + l] = d1 * static_cast<float>(q1) - min1;
                    }
                }
            }
            return true;
        }
        case DType::Q6_K: {
            const size_t n_sb = numel / 256;
            for (size_t sb = 0; sb < n_sb; ++sb) {
                const uint8_t* bp = raw + sb * 210;
                const uint8_t* ql = bp;
                const uint8_t* qh = bp + 128;
                const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192);
                const float    d  = rd_f16_le(bp + 208);
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* ql_p = ql + n * 64;
                    const uint8_t* qh_p = qh + n * 32;
                    const int8_t*  sc_p = sc + n * 8;
                    float* on = out.data() + sb * 256 + n * 128;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l >> 4;
                        const uint8_t qlo0 = ql_p[l];
                        const uint8_t qlo1 = ql_p[l + 32];
                        const uint8_t qhi  = qh_p[l];
                        const int q1 = static_cast<int>((qlo0 & 0xF) | (((qhi >> 0) & 3) << 4)) - 32;
                        const int q2 = static_cast<int>((qlo1 & 0xF) | (((qhi >> 2) & 3) << 4)) - 32;
                        const int q3 = static_cast<int>((qlo0 >> 4)  | (((qhi >> 4) & 3) << 4)) - 32;
                        const int q4 = static_cast<int>((qlo1 >> 4)  | (((qhi >> 6) & 3) << 4)) - 32;
                        on[l +  0] = d * sc_p[is + 0] * q1;
                        on[l + 32] = d * sc_p[is + 2] * q2;
                        on[l + 64] = d * sc_p[is + 4] * q3;
                        on[l + 96] = d * sc_p[is + 6] * q4;
                    }
                }
            }
            return true;
        }
        case DType::Q2_K: {
            const size_t n_sb = numel / 256u;
            for (size_t sb = 0; sb < n_sb; ++sb) {
                const uint8_t* bp = raw + sb * 84u;
                const uint8_t* scales = bp;
                const uint8_t* qs = bp + 16u;
                const float d    = rd_f16_le(bp + 80u);
                const float dmin = rd_f16_le(bp + 82u);
                float* y = out.data() + sb * 256u;
                int is = 0;
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* q = qs + n * 32;
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc = scales[is++];
                        float dl = d * static_cast<float>(sc & 0x0Fu);
                        float ml = dmin * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>((q[l] >> shift) & 3u) - ml;
                        sc = scales[is++];
                        dl = d * static_cast<float>(sc & 0x0Fu);
                        ml = dmin * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>((q[l + 16] >> shift) & 3u) - ml;
                        shift += 2;
                    }
                }
            }
            return true;
        }
        case DType::Q3_K: {
            const size_t n_sb = numel / 256u;
            constexpr uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
            for (size_t sb = 0; sb < n_sb; ++sb) {
                const uint8_t* bp = raw + sb * 110u;
                const uint8_t* hm = bp;
                const uint8_t* qs = bp + 32u;
                const float d_all = rd_f16_le(bp + 108u);
                uint32_t aux[4] = {};
                std::memcpy(aux, bp + 96u, 12u);
                const uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
                aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
                aux[0] = (aux[0] & km2) | (((tmp >> 0) & km1) << 4);
                aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
                uint8_t sc[16];
                std::memcpy(sc, aux, 16u);
                float* y = out.data() + sb * 256u;
                uint8_t m = 1u;
                int is = 0;
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* q = qs + n * 32;
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        float dl = d_all * static_cast<float>(static_cast<int>(sc[is++]) - 32);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>(static_cast<int>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4));
                        dl = d_all * static_cast<float>(static_cast<int>(sc[is++]) - 32);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>(static_cast<int>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4));
                        shift += 2;
                        m = static_cast<uint8_t>(m << 1);
                    }
                }
            }
            return true;
        }
        case DType::IQ4_NL: {
            const size_t n_blk = numel / 32u;
            for (size_t b = 0; b < n_blk; ++b) {
                const uint8_t* bp = raw + b * 18u;
                const float d = rd_f16_le(bp);
                const uint8_t* qs = bp + 2u;
                for (size_t j = 0; j < 16u; ++j) {
                    out[b * 32u + j]       = d * static_cast<float>(kValuesIq4NlHost[qs[j] & 0x0Fu]);
                    out[b * 32u + j + 16u] = d * static_cast<float>(kValuesIq4NlHost[qs[j] >> 4u]);
                }
            }
            return true;
        }
        case DType::IQ4_XS: {
            const size_t n_sb = numel / 256u;
            for (size_t sb = 0; sb < n_sb; ++sb) {
                const uint8_t* bp = raw + sb * 136u;
                const float d = rd_f16_le(bp);
                const uint16_t sh = static_cast<uint16_t>(bp[2]) | (static_cast<uint16_t>(bp[3]) << 8);
                const uint8_t* sl = bp + 4u;
                const uint8_t* qs = bp + 8u;
                float* y = out.data() + sb * 256u;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = static_cast<int>((sl[ib / 2] >> (4 * (ib & 1))) & 0x0Fu) |
                                   static_cast<int>(((sh >> (2 * ib)) & 3u) << 4);
                    const float dl = d * static_cast<float>(ls - 32);
                    const uint8_t* q = qs + ib * 16;
                    for (int j = 0; j < 16; ++j) {
                        y[ib * 32 + j]      = dl * static_cast<float>(kValuesIq4NlHost[q[j] & 0x0Fu]);
                        y[ib * 32 + j + 16] = dl * static_cast<float>(kValuesIq4NlHost[q[j] >> 4u]);
                    }
                }
            }
            return true;
        }
        default:
            return false;
    }
}

struct GpuTensor {
    int          cols     = 0;
    int          rows     = 0;
    BufferHandle buf      = {};
    bool         is_cache = false;
    int          ring_len = 0;
    bool         is_f16   = false;

    size_t numel() const noexcept {
        return (rows > 0 && cols > 0) ? static_cast<size_t>(rows) * static_cast<size_t>(cols) : 0u;
    }
};

struct GpuWeightShard {
    int          row_start  = 0;
    int          rows       = 0;
    size_t       qs_bytes   = 0;
    BufferHandle buf        = {};
    BufferHandle scales_buf = {};
    BufferHandle biases_buf = {};
};

struct GpuWeight {
    std::string                 name;
    std::vector<int64_t>        dims;
    DType                       dtype             = DType::F32;
    int                         cols              = 0; // in_features (K)
    int                         rows              = 0; // out_features (N)
    size_t                      numel             = 0;
    size_t                      raw_bytes         = 0; // total compressed weight bytes (for roofline reporting)
    size_t                      qs_bytes          = 0; // byte length of buf (qs / raw weights)
    BufferHandle                buf               = {};
    BufferHandle                scales_buf        = {};
    BufferHandle                biases_buf        = {};
    std::vector<GpuWeightShard> shards;                // non-empty when row-sharded (<= 64 MiB/GPUBuffer)
    uint32_t                    row_scale_u32     = 0; // u32 words per row in scales_buf / biases_buf (or meta for Q5_0)
    bool                        is_split_quant    = false;
    bool                        is_mlx_affine     = false;
    int                         mlx_bits          = 0;
    int                         mlx_group_size    = 0;
    bool                        mlx_scale_is_bf16 = false;
};

struct GpuCacheBank {
    ResolvedCacheSpec         spec;
    std::vector<BufferHandle> layers;
    std::vector<int>          filled;
    bool                      is_f16 = false;
};

inline float rd_packed_half(const uint32_t* words, size_t row_u32, size_t r, size_t g, bool is_bf16) noexcept {
    const uint32_t w = words[r * row_u32 + (g >> 1)];
    const uint16_t h = static_cast<uint16_t>((g & 1u) ? (w >> 16) : (w & 0xFFFFu));
    return is_bf16 ? bf16_to_fp32(h) : fp16_to_fp32(h);
}

bool dequantize_split_quant_host_to_f32(DType dtype,
                                        int rows,
                                        int cols,
                                        uint32_t row_scale_u32,
                                        const uint8_t* qs,
                                        const uint32_t* scales,
                                        std::vector<float>& out) {
    const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    out.resize(numel);
    if (numel == 0) return true;
    if (dtype == DType::Q8_0) {
        const size_t n_blk = static_cast<size_t>(cols) / 32u;
        for (int r = 0; r < rows; ++r) {
            const int8_t* rq = reinterpret_cast<const int8_t*>(qs + static_cast<size_t>(r) * static_cast<size_t>(cols));
            float* dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
            for (size_t b = 0; b < n_blk; ++b) {
                const float d = rd_packed_half(scales, row_scale_u32, static_cast<size_t>(r), b, false);
                for (size_t i = 0; i < 32u; ++i) {
                    dst[b * 32u + i] = d * static_cast<float>(rq[b * 32u + i]);
                }
            }
        }
        return true;
    }
    if (dtype == DType::Q4_0) {
        const size_t n_blk = static_cast<size_t>(cols) / 32u;
        for (int r = 0; r < rows; ++r) {
            const uint8_t* rq = qs + static_cast<size_t>(r) * n_blk * 16u;
            float* dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
            for (size_t b = 0; b < n_blk; ++b) {
                const float d = rd_packed_half(scales, row_scale_u32, static_cast<size_t>(r), b, false);
                const uint8_t* bp = rq + b * 16u;
                for (size_t j = 0; j < 16u; ++j) {
                    dst[b * 32u + j]       = d * static_cast<float>(static_cast<int>(bp[j] & 0xFu) - 8);
                    dst[b * 32u + j + 16u] = d * static_cast<float>(static_cast<int>(bp[j] >> 4u) - 8);
                }
            }
        }
        return true;
    }
    if (dtype == DType::Q5_0) {
        const size_t n_blk = static_cast<size_t>(cols) / 32u;
        for (int r = 0; r < rows; ++r) {
            const uint8_t*  rq    = qs + static_cast<size_t>(r) * n_blk * 16u;
            const uint32_t* rmeta = scales + static_cast<size_t>(r) * static_cast<size_t>(row_scale_u32);
            float* dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
            for (size_t b = 0; b < n_blk; ++b) {
                const uint32_t qh   = rmeta[b];
                const uint32_t sc_w = rmeta[n_blk + (b >> 1u)];
                const uint16_t d16  = static_cast<uint16_t>((b & 1u) ? (sc_w >> 16) : (sc_w & 0xFFFFu));
                const float    d    = fp16_to_fp32(d16);
                const uint8_t* bp   = rq + b * 16u;
                for (size_t j = 0; j < 16u; ++j) {
                    const uint32_t xh0 = ((qh >> j) & 1u) << 4u;
                    const uint32_t xh1 = ((qh >> (j + 16u)) & 1u) << 4u;
                    const int q0 = static_cast<int>((bp[j] & 0xFu) | xh0) - 16;
                    const int q1 = static_cast<int>((bp[j] >> 4u) | xh1) - 16;
                    dst[b * 32u + j]       = d * static_cast<float>(q0);
                    dst[b * 32u + j + 16u] = d * static_cast<float>(q1);
                }
            }
        }
        return true;
    }
    if (dtype == DType::Q6_K) {
        const size_t n_sb = static_cast<size_t>(cols) / 256u;
        for (int r = 0; r < rows; ++r) {
            const uint8_t* rq = qs + static_cast<size_t>(r) * n_sb * 208u;
            float* dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
            for (size_t sb = 0; sb < n_sb; ++sb) {
                const uint8_t* bp = rq + sb * 208u;
                const uint8_t* ql = bp;
                const uint8_t* qh = bp + 128u;
                const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192u);
                const float    d  = rd_packed_half(scales, row_scale_u32, static_cast<size_t>(r), sb, false);
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* ql_p = ql + n * 64;
                    const uint8_t* qh_p = qh + n * 32;
                    const int8_t*  sc_p = sc + n * 8;
                    float* on = dst + sb * 256u + static_cast<size_t>(n) * 128u;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l >> 4;
                        const uint8_t qlo0 = ql_p[l];
                        const uint8_t qlo1 = ql_p[l + 32];
                        const uint8_t qhi  = qh_p[l];
                        const int q1 = static_cast<int>((qlo0 & 0xF) | (((qhi >> 0) & 3) << 4)) - 32;
                        const int q2 = static_cast<int>((qlo1 & 0xF) | (((qhi >> 2) & 3) << 4)) - 32;
                        const int q3 = static_cast<int>((qlo0 >> 4)  | (((qhi >> 4) & 3) << 4)) - 32;
                        const int q4 = static_cast<int>((qlo1 >> 4)  | (((qhi >> 6) & 3) << 4)) - 32;
                        on[l +  0] = d * sc_p[is + 0] * q1;
                        on[l + 32] = d * sc_p[is + 2] * q2;
                        on[l + 64] = d * sc_p[is + 4] * q3;
                        on[l + 96] = d * sc_p[is + 6] * q4;
                    }
                }
            }
        }
        return true;
    }
    if (dtype == DType::Q2_K) {
        const size_t n_sb = static_cast<size_t>(cols) / 256u;
        for (int r = 0; r < rows; ++r) {
            const uint8_t*  rq    = qs + static_cast<size_t>(r) * n_sb * 80u;
            const uint32_t* rmeta = scales + static_cast<size_t>(r) * static_cast<size_t>(row_scale_u32);
            float* dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
            for (size_t sb = 0; sb < n_sb; ++sb) {
                const uint8_t* sc_p = rq + sb * 80u;
                const uint8_t* qs_p = sc_p + 16u;
                const uint32_t dm   = rmeta[sb];
                const float d    = fp16_to_fp32(static_cast<uint16_t>(dm & 0xFFFFu));
                const float dmin = fp16_to_fp32(static_cast<uint16_t>(dm >> 16u));
                float* y = dst + sb * 256u;
                int is = 0;
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* q = qs_p + n * 32;
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc = sc_p[is++];
                        float dl = d * static_cast<float>(sc & 0x0Fu), ml = dmin * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>((q[l] >> shift) & 3u) - ml;
                        sc = sc_p[is++];
                        dl = d * static_cast<float>(sc & 0x0Fu); ml = dmin * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>((q[l + 16] >> shift) & 3u) - ml;
                        shift += 2;
                    }
                }
            }
        }
        return true;
    }
    if (dtype == DType::Q3_K) {
        const size_t n_sb = static_cast<size_t>(cols) / 256u;
        constexpr uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
        for (int r = 0; r < rows; ++r) {
            const uint8_t*  rq    = qs + static_cast<size_t>(r) * n_sb * 96u;
            const uint32_t* rmeta = scales + static_cast<size_t>(r) * static_cast<size_t>(row_scale_u32);
            float* dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
            for (size_t sb = 0; sb < n_sb; ++sb) {
                const uint8_t* hm = rq + sb * 96u;
                const uint8_t* q_base = hm + 32u;
                const uint32_t* mp = rmeta + sb * 4u;
                const float d_all = fp16_to_fp32(static_cast<uint16_t>(mp[3] & 0xFFFFu));
                uint32_t aux[4] = {mp[0], mp[1], mp[2], 0u};
                const uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
                aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
                aux[0] = (aux[0] & km2) | (((tmp >> 0) & km1) << 4);
                aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
                uint8_t sc[16];
                std::memcpy(sc, aux, 16u);
                float* y = dst + sb * 256u;
                uint8_t m = 1u;
                int is = 0;
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* q = q_base + n * 32;
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        float dl = d_all * static_cast<float>(static_cast<int>(sc[is++]) - 32);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>(static_cast<int>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4));
                        dl = d_all * static_cast<float>(static_cast<int>(sc[is++]) - 32);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>(static_cast<int>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4));
                        shift += 2;
                        m = static_cast<uint8_t>(m << 1);
                    }
                }
            }
        }
        return true;
    }
    if (dtype == DType::IQ4_NL) {
        const size_t n_blk = static_cast<size_t>(cols) / 32u;
        for (int r = 0; r < rows; ++r) {
            const uint8_t* rq = qs + static_cast<size_t>(r) * n_blk * 16u;
            float* dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
            for (size_t b = 0; b < n_blk; ++b) {
                const float d = rd_packed_half(scales, row_scale_u32, static_cast<size_t>(r), b, false);
                const uint8_t* bp = rq + b * 16u;
                for (size_t j = 0; j < 16u; ++j) {
                    dst[b * 32u + j]       = d * static_cast<float>(kValuesIq4NlHost[bp[j] & 0x0Fu]);
                    dst[b * 32u + j + 16u] = d * static_cast<float>(kValuesIq4NlHost[bp[j] >> 4u]);
                }
            }
        }
        return true;
    }
    if (dtype == DType::IQ4_XS) {
        const size_t n_sb = static_cast<size_t>(cols) / 256u;
        for (int r = 0; r < rows; ++r) {
            const uint8_t*  rq    = qs + static_cast<size_t>(r) * n_sb * 128u;
            const uint32_t* rmeta = scales + static_cast<size_t>(r) * static_cast<size_t>(row_scale_u32);
            float* dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
            for (size_t sb = 0; sb < n_sb; ++sb) {
                const uint32_t m0 = rmeta[sb * 2u + 0u];
                const uint32_t m1 = rmeta[sb * 2u + 1u];
                const float    d  = fp16_to_fp32(static_cast<uint16_t>(m0 & 0xFFFFu));
                const uint32_t sh = m0 >> 16u;
                const uint8_t* q_sb = rq + sb * 128u;
                float* y = dst + sb * 256u;
                for (uint32_t ib = 0; ib < 8u; ++ib) {
                    const uint32_t ls = ((m1 >> (ib * 4u)) & 0x0Fu) | (((sh >> (ib * 2u)) & 3u) << 4u);
                    const float dl = d * static_cast<float>(static_cast<int>(ls) - 32);
                    const uint8_t* q = q_sb + ib * 16u;
                    for (uint32_t j = 0; j < 16u; ++j) {
                        y[ib * 32u + j]       = dl * static_cast<float>(kValuesIq4NlHost[q[j] & 0x0Fu]);
                        y[ib * 32u + j + 16u] = dl * static_cast<float>(kValuesIq4NlHost[q[j] >> 4u]);
                    }
                }
            }
        }
        return true;
    }
    return false;
}

bool dequantize_mlx_affine_host_to_f32(int rows,
                                       int cols,
                                       int bits,
                                       int group_size,
                                       uint32_t row_scale_u32,
                                       bool is_bf16,
                                       const uint32_t* qs,
                                       const uint32_t* scales,
                                       const uint32_t* biases,
                                       std::vector<float>& out) {
    const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    out.resize(numel);
    if (numel == 0) return true;
    const int vals_per_u32 = 32 / std::max(1, bits);
    const size_t row_u32   = static_cast<size_t>(cols) / static_cast<size_t>(vals_per_u32);
    const uint32_t mask    = (bits == 4) ? 0xFu : 0xFFu;
    for (int r = 0; r < rows; ++r) {
        const uint32_t* rq = qs + static_cast<size_t>(r) * row_u32;
        float* dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
        for (int c = 0; c < cols; ++c) {
            const size_t g = static_cast<size_t>(c / group_size);
            const float sc = rd_packed_half(scales, row_scale_u32, static_cast<size_t>(r), g, is_bf16);
            const float bi = rd_packed_half(biases, row_scale_u32, static_cast<size_t>(r), g, is_bf16);
            const uint32_t word = rq[static_cast<size_t>(c / vals_per_u32)];
            const uint32_t q    = (word >> static_cast<uint32_t>((c % vals_per_u32) * bits)) & mask;
            dst[c] = static_cast<float>(q) * sc + bi;
        }
    }
    return true;
}

// Bucketed GPU scratch buffer pool to avoid per-step GPU allocation overhead
struct ScratchPool {
    std::unordered_map<size_t, std::vector<BufferHandle>> free_buckets;
    std::vector<std::pair<size_t, BufferHandle>>          in_use;

    static size_t bucket_size(size_t bytes) noexcept {
        size_t b = 256;
        while (b < bytes) b <<= 1;
        return b;
    }

    BufferHandle acquire(WgpuHal& hal, size_t bytes) {
        const size_t bsz = bucket_size(std::max<size_t>(16, bytes));
        auto& vec = free_buckets[bsz];
        BufferHandle h{};
        if (!vec.empty()) {
            h = vec.back();
            vec.pop_back();
        } else {
            h = hal.create_buffer(bsz, wgpu_hal::BUF_DEFAULT, "llmoo_scratch");
        }
        if (h.valid()) {
            in_use.push_back({bsz, h});
        }
        return h;
    }

    void release_all() {
        for (auto& [bsz, h] : in_use) {
            free_buckets[bsz].push_back(h);
        }
        in_use.clear();
    }

    void destroy_all(WgpuHal& hal) {
        release_all();
        for (auto& [_, vec] : free_buckets) {
            for (auto& h : vec) hal.destroy_buffer(h);
        }
        free_buckets.clear();
    }
};

// Uniform parameter blocks (strictly 16-byte aligned, matching WGSL structs)
struct alignas(16) EmbParams       { uint32_t L, D, vocab_size, pad0; };
struct alignas(16) MatmulParams    { uint32_t M, N, K, has_bias, transpose_b, grid_x, pad0, pad1; };
struct alignas(16) RmsNormParams   { uint32_t rows, cols, group_dim, has_weight, add_one; float eps; uint32_t pad0, pad1; };
struct alignas(16) LayerNormParams { uint32_t rows, cols, has_weight, has_bias; float eps; uint32_t pad0, pad1, pad2; };
struct alignas(16) L2NormParams    { uint32_t rows, cols; float eps; uint32_t pad0; };
struct alignas(16) RopeParams      { uint32_t L, n_head, head_dim, rope_dim, n_past, interleaved, has_freqs, freqs_len; float freq_base, freq_scale; uint32_t inverse, pad0; };
struct alignas(16) Rope2DParams    { uint32_t L, n_head, head_dim, rope_dim, H, W, interleaved, has_freqs, freqs_len; float freq_base; uint32_t inverse, pad0; };
struct alignas(16) CacheParams     { uint32_t L, D, n_past, cache_len, mode, ring_len, pad0, pad1; };
struct alignas(16) AttnParams      { uint32_t Lq, Lk, n_head, n_head_kv, head_dim, n_past, ring_len, attn_mode; float scale, softcap; uint32_t pad0, pad1; };
struct alignas(16) UnaryParams     { uint32_t n, op_code, use_w_scalar, pad0; float alpha, beta; uint32_t pad2, pad3; };
struct alignas(16) BinaryParams    { uint32_t out_rows, out_cols, a_rows, a_cols, b_rows, b_cols, op_code, pad0; };
struct alignas(16) ReduceParams    { uint32_t rows, cols, op_code, axis_mode; };
struct alignas(16) WhereParams     { uint32_t out_rows, out_cols, c_rows, c_cols, t_rows, t_cols, f_rows, f_cols, has_t, has_f; float scalar; uint32_t pad0; };
struct alignas(16) ConcatParams    { uint32_t rows, cols_a, cols_b, pad0; };
struct alignas(16) RepeatTileParams{ uint32_t in_rows, in_cols, repeats, axis_mode; };
struct alignas(16) RepeatKvParams  { uint32_t L, n_head, n_head_kv, head_dim; };
struct alignas(16) GroupNormParams { uint32_t N, C, spatial, num_groups, has_weight, has_bias; float eps; uint32_t pad0; };
struct alignas(16) Conv2DNhwcParams{ uint32_t N, H_in, W_in, C_in, H_out, W_out, C_out, KH, KW, stride, padding, dilation, groups, w_cin, has_bias, pad0; };
struct alignas(16) Spatial2DParams { uint32_t N, H_in, W_in, C, H_out, W_out, KH, KW, stride, padding, scale_factor, mode; };
struct alignas(16) ElemChainParams { uint32_t n, cols, pad0, pad1; float c[16]; };
struct alignas(16) AddInplParams   { uint32_t n, pad0; float alpha; uint32_t pad1; };
struct alignas(16) SliceParams     { uint32_t rows, in_cols, offset, out_cols; };
struct alignas(16) SliceQkvParams  { uint32_t rows, d, head_dim, pad1; };
struct alignas(16) Conv3DParams {
    uint32_t N, T_in, H_in, W_in;
    uint32_t C_in, T_out, H_out, W_out;
    uint32_t C_out, kT, kH, kW;
    uint32_t st, sh, sw, dil;
    uint32_t pt, ph, pw, pad_mode;
    uint32_t groups, w_cin, has_bias, pad0;
};
struct alignas(16) DepthToSpace3DParams {
    uint32_t N, T, H, W;
    uint32_t C_in, C_out, up_t, up_h;
    uint32_t up_w, drop_t, mode, T_out;
};
struct alignas(16) ConvTranspose1DParams {
    uint32_t B, L_in, C_in, L_out;
    uint32_t C_out, K, stride, pad;
    uint32_t dil, groups, w_cin, has_bias;
};
struct alignas(16) SnakeBetaCoreParams { uint32_t total_rows, C, pad0, pad1; };
struct alignas(16) SnakeUpDown1DParams { uint32_t B, L_in, C, L_out, K, mode, pad_l, trim; };
struct alignas(16) ApplyRopeParams     { uint32_t S, H, hd, half_rot, cos_cols, per_head, interleaved, cos_rows; };
struct alignas(16) AdaLnModParams      {
    uint32_t L, D, mod_rows, mod_cols;
    uint32_t idx_rows, has_mod, has_idx, has_sst;
    uint32_t sc_off; int32_t sh_off; uint32_t sst_rows, pad0;
};
struct alignas(16) Dim2Params      { uint32_t rows, cols, pad0, pad1; };
struct alignas(16) Conv1DParams    { uint32_t L_in, C_in, L_out, C_out, K, stride, padding, dilation, groups, w_cin, has_bias, pad0; };
struct alignas(16) ArgmaxParams    { uint32_t offset, len, pad0, pad1; };
struct alignas(16) CeParams        { uint32_t rows, cols; float inv_scale; int32_t ignore_index; uint32_t grid_x, pad0, pad1, pad2; };
struct alignas(16) MseParams       { uint32_t n; float inv_n; uint32_t pad0, pad1; };
struct alignas(16) BwdDwParams     { uint32_t M, N, K, accumulate; };
struct alignas(16) BwdDbParams     { uint32_t M, N, accumulate, pad0; };
struct alignas(16) ActBwdParams    { uint32_t n, op_code; float alpha, beta; };
struct alignas(16) GluBwdParams    { uint32_t n, op_code, pad0, pad1; };
struct alignas(16) BinaryBwdParams {
    uint32_t out_rows, out_cols;
    uint32_t a_rows, a_cols;
    uint32_t b_rows, b_cols;
    uint32_t dst_rows, dst_cols;
    uint32_t op_code, target_is_b, accumulate, pad0;
};
struct alignas(16) SoftmaxBwdParams       { uint32_t rows, cols, axis_mode, pad0; };
struct alignas(16) RepeatBwdParams        { uint32_t in_rows, in_cols, repeats, rdim; uint32_t mode, pad0, pad1, pad2; };
struct alignas(16) GroupNormBwdDwDbParams { uint32_t N, C, spatial, num_groups; uint32_t has_weight, has_bias, acc_w, acc_b; };
struct alignas(16) RmsBwdDwParams  { uint32_t rows, cols, group_dim, accumulate; float eps; uint32_t pad0, pad1, pad2; };
struct alignas(16) LnBwdDxParams   { uint32_t rows, cols, has_weight, pad0; float eps; uint32_t pad1, pad2, pad3; };
struct alignas(16) LnBwdDwDbParams { uint32_t rows, cols, has_weight, has_bias, acc_w; float eps; uint32_t acc_b, pad1; };
struct alignas(16) AttnBwdParams   { uint32_t L, n_head, n_head_kv, head_dim, causal; float scale; uint32_t Lk, pad1; };
struct alignas(16) GradNormParams  { uint32_t n, pad0, pad1, pad2; };
struct alignas(16) AdamWParams     { uint32_t n, pad0; float lr, wd, beta1, beta2, eps, bc1, bc2, grad_scale; uint32_t pad1, pad2; };
struct alignas(16) SgdParams       { uint32_t n, use_momentum; float lr, wd, momentum, grad_scale; uint32_t pad0, pad1; };
struct alignas(16) TopKParams      { uint32_t rows, E, K, norm_topk; float routed_scale; uint32_t pad0, pad1, pad2; };
struct alignas(16) FusedRouterTopKParams { uint32_t rows, E, K, norm_topk; float routed_scale; uint32_t pad0, pad1, pad2; float c[16]; };
struct alignas(16) MoeRefStage1Params { uint32_t T, D, FF, E, K, act_mode, gate_gguf, up_gguf, packed_gu, has_up, pad0, pad1; };
struct alignas(16) MoeRefDownParams   { uint32_t T, D, FF, E, K, down_gguf, pad0, pad1; };
struct alignas(16) MoeBucketParams    { uint32_t T, K, E, block_m, max_tiles, max_m_padded, pad0, pad1; };
struct alignas(16) MoeGatherParams    { uint32_t max_m_padded, D, pad0, pad1; };
struct alignas(16) MoeGroupedGateUpParams { uint32_t D, FF, E, block_m, act_mode, gate_gguf, up_gguf, packed_gu, has_up, pad0, pad1, pad2; };
struct alignas(16) MoeGroupedDownParams   { uint32_t D, FF, E, block_m, down_gguf, pad0, pad1, pad2; };
struct alignas(16) MoeCombineParams       { uint32_t T, D, K, pad0; };
struct alignas(16) RopeRaggedParams       { uint32_t L, n_head, head_dim, rope_dim, interleaved, has_freqs, freqs_len, pad0; float freq_base, freq_scale; uint32_t pad1, pad2; };
struct alignas(16) PagedKvScatterParams   { uint32_t T_total, D, page_size, max_pages_per_seq; };
struct alignas(16) VarlenPagedAttnParams  { uint32_t T_total, n_head, n_head_kv, head_dim, page_size, max_pages_per_seq, window, max_steps; float scale, softcap; uint32_t pad1, pad2; };
struct alignas(16) SlotStateWriteParams   { uint32_t B, state_len, D, pad0; };
struct alignas(16) LinearExtParams        { uint32_t M, N, K, has_bias, has_residual, grid_x, extra0, extra1; };
struct alignas(16) QkvParams              { uint32_t M, Nq, Nk, Nv, K, has_bias, grid_x, extra0, extra1, pad0, pad1, pad2; };
struct alignas(16) GateUpParams           { uint32_t M, N, K, act_mode, grid_x, extra0, extra1, pad0; };
struct alignas(16) EmbQuantParams         { uint32_t L, D, vocab_size, extra0, extra1, pad0, pad1, pad2; };
struct alignas(16) FusedResidualRmsParams { uint32_t rows, cols, has_weight, add_one; float eps; uint32_t pad0, pad1, pad2; };
struct alignas(16) RopeCacheParams        { uint32_t L, n_head, head_dim, rope_dim, n_past, interleaved, has_freqs, freqs_len; float freq_base, freq_scale; uint32_t cache_len, cache_mode, ring_len, pad0, pad1, pad2; };
struct alignas(16) Split3Params           { uint32_t M, Nq, Nk, Nv, pad0, pad1, pad2, pad3; };
struct alignas(16) ArgmaxStageParams      { uint32_t offset, len, n_wg, pad0; };
struct alignas(16) PasteColsParams        { uint32_t M, N, col_start, col_count, has_residual, pad0, pad1, pad2; };

} // namespace

struct WgpuBackend::Impl {
    mutable WgpuHal                                  hal;
    std::string                                      name_str = "WGPU";
    ModelConfig                                      cfg;
    size_t                                           max_weight_shard_bytes = 64ULL * 1024ULL * 1024ULL;
    int                                              stream_burst_override  = 0;
    // 当前执行的计划 step（携带编译期 Pass 7 选出的 kernel_choices）；为空时使用默认启发式
    const FusedExecStep*                             active_step            = nullptr;
    std::unordered_map<std::string, GpuWeight>       weights;
    std::vector<std::string>                         weight_order;
    std::unordered_map<std::string, GpuCacheBank>    caches;
    std::unordered_map<std::string, BufferHandle>    adam_m;
    std::unordered_map<std::string, BufferHandle>    adam_v;
    int                                              adam_step = 0;

    struct PackedMoeCache {
        int          E  = 0;
        int          FF = 0;
        int          D  = 0;
        BufferHandle w_gate{};
        BufferHandle w_up{};
        BufferHandle w_down{};
        bool         has_up = false;
    };
    std::unordered_map<std::string, PackedMoeCache>  packed_moe_cache;

    struct FusedQkvEntry {
        GpuWeight    w;
        BufferHandle bias_buf{};
        bool         has_bias = false;
        uint32_t     Nq = 0, Nk = 0, Nv = 0;
    };
    std::unordered_map<std::string, FusedQkvEntry>   fused_qkv_cache;
    size_t                                           fused_qkv_bytes = 0;

    // Device-resident PagedKvPool mirrors keyed by pool_id (owned by WgpuBackend::Impl, safe lifetime!)
    struct WgpuPagedBank {
        std::vector<BufferHandle> layers;
        int                       page_size   = 16;
        int                       num_pages   = 0;
        int                       feature_dim = 0;
        int                       window      = 0;
    };
    struct WgpuSlotBank {
        std::vector<BufferHandle> layers;
        int                       max_concurrent_seqs = 256;
        int                       state_len           = 1;
        int                       feature_dim         = 0;
    };
    struct WgpuPagedPoolState {
        uint64_t                                      reset_generation = 0;
        std::unordered_map<std::string, WgpuPagedBank> paged_banks;
        std::unordered_map<std::string, WgpuSlotBank>  slot_banks;
    };
    std::unordered_map<uint64_t, WgpuPagedPoolState> paged_pools;

    ScratchPool scratch;

    // Persistent host-upload / readback helper buffers
    BufferHandle d_tokens{};
    BufferHandle d_inputs{};
    BufferHandle d_labels{};
    BufferHandle d_targets{};
    BufferHandle d_losses{};
    BufferHandle d_corrects{};
    BufferHandle d_argmax{};
    BufferHandle d_argmax_val{};
    BufferHandle d_argmax_idx{};
    BufferHandle d_gen_tokens{};
    BufferHandle d_norm_part{};
    BufferHandle d_pos_ids{};
    BufferHandle d_seq_ids{};
    BufferHandle d_page_table{};
    BufferHandle d_cu_seqlens{};
    BufferHandle d_state_slots{};

    struct PagedCacheRef {
        std::string  cache_name;
        int          layer_idx = 0;
        int          window    = 0;
        BufferHandle buf{};
    };

    struct Grid3D {
        int t = 0;
        int h = 0;
        int w = 0;
        bool valid() const noexcept { return t > 0 && h > 0 && w > 0; }
    };

    struct ExecCtx {
        int                                            batch             = 1;
        int                                            num_batches       = 1;
        int                                            n_past            = 0;
        bool                                           is_training       = false;
        BufferHandle                                   tokens_buf{};
        int                                            n_tokens          = 0;
        const CompiledIR*                              compiled          = nullptr;
        size_t                                         op_idx            = 0;
        std::unordered_map<std::string, GpuTensor>     slots;
        std::unordered_map<std::string, Grid3D>        slot_grid_3d;
        // Phase 3B ragged/paged execution context
        const RaggedBatchEnvelope*                     ragged_env        = nullptr;
        PagedKvPool*                                   paged_pool        = nullptr;
        WgpuPagedPoolState*                            paged_state       = nullptr;
        BufferHandle                                   pos_ids_buf{};
        BufferHandle                                   seq_ids_buf{};
        BufferHandle                                   page_table_buf{};
        BufferHandle                                   cu_seqlens_buf{};
        BufferHandle                                   state_slots_buf{};
        int                                            max_pages_per_seq = 1;
        int                                            max_k_steps       = 1;
        std::unordered_map<std::string, PagedCacheRef> paged_refs;
    };

    Impl() {
        if (hal.init()) {
            name_str     = hal.device_name();
            d_argmax     = hal.create_buffer(16,  wgpu_hal::BUF_DEFAULT, "llmoo_argmax");
            d_argmax_val = hal.create_buffer(256, wgpu_hal::BUF_DEFAULT, "llmoo_argmax_val");
            d_argmax_idx = hal.create_buffer(256, wgpu_hal::BUF_DEFAULT, "llmoo_argmax_idx");
        } else {
            name_str = "WGPU(unavailable)";
        }
    }

    ~Impl() {
        release_all();
    }

    void release_weights_and_opt() {
        for (auto& [_, w] : weights) {
            hal.destroy_buffer(w.buf);
            hal.destroy_buffer(w.scales_buf);
            hal.destroy_buffer(w.biases_buf);
            for (auto& sh : w.shards) {
                hal.destroy_buffer(sh.buf);
                hal.destroy_buffer(sh.scales_buf);
                hal.destroy_buffer(sh.biases_buf);
            }
            w.shards.clear();
        }
        weights.clear();
        weight_order.clear();
        for (auto& [_, fq] : fused_qkv_cache) {
            hal.destroy_buffer(fq.w.buf);
            hal.destroy_buffer(fq.w.scales_buf);
            hal.destroy_buffer(fq.w.biases_buf);
            hal.destroy_buffer(fq.bias_buf);
        }
        fused_qkv_cache.clear();
        fused_qkv_bytes = 0;
        for (auto& [_, b] : adam_m) hal.destroy_buffer(b);
        for (auto& [_, b] : adam_v) hal.destroy_buffer(b);
        adam_m.clear();
        adam_v.clear();
        adam_step = 0;
        for (auto& [_, pm] : packed_moe_cache) {
            hal.destroy_buffer(pm.w_gate);
            hal.destroy_buffer(pm.w_up);
            hal.destroy_buffer(pm.w_down);
        }
        packed_moe_cache.clear();
    }

    void release_caches() {
        for (auto& [_, bank] : caches) {
            for (auto& b : bank.layers) hal.destroy_buffer(b);
        }
        caches.clear();
    }

    void release_paged_pools() {
        for (auto& [_, ps] : paged_pools) {
            for (auto& [__, pb] : ps.paged_banks) {
                for (auto& b : pb.layers) hal.destroy_buffer(b);
            }
            for (auto& [__, sb] : ps.slot_banks) {
                for (auto& b : sb.layers) hal.destroy_buffer(b);
            }
        }
        paged_pools.clear();
    }

    WgpuPagedPoolState& ensure_paged_pool(const PagedKvPool& pool) {
        auto& st = paged_pools[pool.pool_id()];
        if (st.reset_generation == pool.reset_generation() &&
            st.paged_banks.size() == pool.paged_banks().size() &&
            st.slot_banks.size() == pool.slot_banks().size()) {
            return st;
        }
        for (auto& [__, pb] : st.paged_banks) for (auto& b : pb.layers) hal.destroy_buffer(b);
        for (auto& [__, sb] : st.slot_banks)  for (auto& b : sb.layers) hal.destroy_buffer(b);
        st.paged_banks.clear();
        st.slot_banks.clear();
        st.reset_generation = pool.reset_generation();

        for (const auto& [name, pb] : pool.paged_banks()) {
            WgpuPagedBank wb;
            wb.page_size   = pb.page_size;
            wb.num_pages   = pb.num_pages;
            wb.feature_dim = pb.feature_dim;
            wb.window      = pb.window;
            const size_t bytes = static_cast<size_t>(pb.num_pages) * static_cast<size_t>(pb.page_size) *
                                 static_cast<size_t>(pb.feature_dim) * sizeof(float);
            wb.layers.resize(static_cast<size_t>(pb.n_layers));
            for (int l = 0; l < pb.n_layers; ++l) {
                wb.layers[static_cast<size_t>(l)] =
                    hal.create_buffer(std::max<size_t>(256, bytes), wgpu_hal::BUF_DEFAULT, name.c_str());
                hal.clear_buffer(wb.layers[static_cast<size_t>(l)]);
            }
            st.paged_banks.emplace(name, std::move(wb));
        }
        for (const auto& [name, sb] : pool.slot_banks()) {
            WgpuSlotBank wb;
            wb.max_concurrent_seqs = sb.max_concurrent_seqs;
            wb.state_len           = sb.state_len;
            wb.feature_dim         = sb.feature_dim;
            const size_t bytes = static_cast<size_t>(sb.max_concurrent_seqs) * static_cast<size_t>(sb.state_len) *
                                 static_cast<size_t>(sb.feature_dim) * sizeof(float);
            wb.layers.resize(static_cast<size_t>(sb.n_layers));
            for (int l = 0; l < sb.n_layers; ++l) {
                wb.layers[static_cast<size_t>(l)] =
                    hal.create_buffer(std::max<size_t>(256, bytes), wgpu_hal::BUF_DEFAULT, name.c_str());
                hal.clear_buffer(wb.layers[static_cast<size_t>(l)]);
            }
            st.slot_banks.emplace(name, std::move(wb));
        }
        return st;
    }

    void release_all() {
        scratch.destroy_all(hal);
        release_paged_pools();
        release_caches();
        release_weights_and_opt();
        hal.destroy_buffer(d_tokens);
        hal.destroy_buffer(d_inputs);
        hal.destroy_buffer(d_labels);
        hal.destroy_buffer(d_targets);
        hal.destroy_buffer(d_losses);
        hal.destroy_buffer(d_corrects);
        hal.destroy_buffer(d_argmax);
        hal.destroy_buffer(d_argmax_val);
        hal.destroy_buffer(d_argmax_idx);
        hal.destroy_buffer(d_gen_tokens);
        hal.destroy_buffer(d_norm_part);
        hal.destroy_buffer(d_pos_ids);
        hal.destroy_buffer(d_seq_ids);
        hal.destroy_buffer(d_page_table);
        hal.destroy_buffer(d_cu_seqlens);
        hal.destroy_buffer(d_state_slots);
    }

    BufferHandle ensure_buf(BufferHandle& buf, size_t needed_bytes, const char* label) {
        const size_t alloc_bytes = align_up_16(std::max<size_t>(256, needed_bytes));
        if (buf.valid() && buf.size >= alloc_bytes) return buf;
        hal.destroy_buffer(buf);
        buf = hal.create_buffer(alloc_bytes, wgpu_hal::BUF_DEFAULT, label);
        return buf;
    }

    GpuTensor alloc_tensor(int cols, int rows) {
        const size_t nbytes = static_cast<size_t>(std::max(1, rows)) *
                              static_cast<size_t>(std::max(1, cols)) * sizeof(float);
        return GpuTensor{cols, rows, scratch.acquire(hal, nbytes), false, 0, false};
    }

    const GpuWeight* find_weight(const std::string& wname) const {
        auto it = weights.find(wname);
        if (it != weights.end()) return &it->second;
        if (wname == "output.weight") {
            auto e = weights.find("token_embd.weight");
            if (e != weights.end()) return &e->second;
        }
        if (wname == "lm_head.weight") {
            auto e = weights.find("model.embed_tokens.weight");
            if (e != weights.end()) return &e->second;
        }
        return nullptr;
    }

    // Pipeline helpers
    PipelineHandle pipe(const char* key, const char* src) {
        return hal.get_or_create_pipeline(key, src, "main");
    }

    void dispatch_unary(BufferHandle x, BufferHandle y, uint32_t n, uint32_t op_code,
                        float alpha = 1.0f, BufferHandle w_scalar = {}, float beta = 0.0f) {
        UnaryParams p{};
        p.n            = n;
        p.op_code      = op_code;
        p.use_w_scalar = w_scalar.valid() ? 1u : 0u;
        p.alpha        = alpha;
        p.beta         = beta;
        BufferHandle ws = w_scalar.valid() ? w_scalar : hal.dummy_buffer();
        hal.dispatch(pipe("unary", wgpu_shaders::kUnary), {x, ws, y}, &p, sizeof(p), grid_1d_256(n));
    }

    void dispatch_binary_2d(BufferHandle a, uint32_t a_rows, uint32_t a_cols,
                            BufferHandle b, uint32_t b_rows, uint32_t b_cols,
                            BufferHandle y, uint32_t out_rows, uint32_t out_cols,
                            uint32_t op_code) {
        BinaryParams p{out_rows, out_cols, a_rows, a_cols, b_rows, b_cols, op_code, 0u};
        hal.dispatch(pipe("binary", wgpu_shaders::kBinary), {a, b, y}, &p, sizeof(p),
                     grid_1d_256(out_rows * out_cols));
    }

    size_t effective_max_shard_bytes() const noexcept {
        const size_t hal_cap = static_cast<size_t>(hal.limits().max_storage_buffer_binding_size / 2ULL);
        const size_t cap     = (hal_cap >= 65536u) ? hal_cap : (64ULL * 1024ULL * 1024ULL);
        return std::max<size_t>(65536u, std::min(max_weight_shard_bytes, cap));
    }

    int shard_row_align() const noexcept {
        const uint32_t align_b = std::max<uint32_t>(256u, hal.limits().min_storage_buffer_offset_alignment);
        return static_cast<int>(std::max<uint32_t>(64u, (align_b + 3u) / 4u));
    }

    size_t compute_rows_per_shard(size_t total_rows, size_t row_qs_bytes, size_t row_sc_bytes) const noexcept {
        const size_t max_b   = effective_max_shard_bytes();
        const size_t per_row = std::max<size_t>(1u, std::max(row_qs_bytes, row_sc_bytes));
        if (total_rows * per_row <= max_b) return total_rows;
        const size_t r_align = static_cast<size_t>(shard_row_align());
        if (total_rows <= r_align) return total_rows;
        size_t rps = max_b / per_row;
        rps = (rps / r_align) * r_align;
        if (rps < r_align) rps = r_align;
        return std::min(total_rows, rps);
    }

    static bool prefer_gemv_short_prefill(uint32_t M, uint32_t N) noexcept {
        if (M <= 3u) return true;
        return (M <= 12u) && (div_ceil_u32(M, 32u) * div_ceil_u32(N, 64u) < 40u);
    }

    // 底层算子目录（wgpu.gemv / wgpu.tile32x64 / wgpu.tile64x64）的编译期选择结果
    enum class WgpuLinTier : uint8_t { Auto, Gemv, Tile32, Tile64 };

    WgpuLinTier active_linear_tier(uint32_t M) const noexcept {
        const std::string* id = active_step ? active_step->kernel_for(static_cast<int>(M)) : nullptr;
        if (!id) return WgpuLinTier::Auto;
        if (*id == "wgpu.gemv") return WgpuLinTier::Gemv;
        if (*id == "wgpu.tile32x64") return WgpuLinTier::Tile32;
        if (*id == "wgpu.tile64x64") return WgpuLinTier::Tile64;
        return WgpuLinTier::Auto;
    }

    static bool tier_use_gemv(WgpuLinTier t, uint32_t M, uint32_t N) noexcept {
        return (t == WgpuLinTier::Auto) ? prefer_gemv_short_prefill(M, N) : (t == WgpuLinTier::Gemv);
    }

    static bool tier_want_tile64(WgpuLinTier t, uint32_t M, uint32_t N) noexcept {
        if (t == WgpuLinTier::Auto) return M >= 64u && (div_ceil_u32(M, 64u) * div_ceil_u32(N, 64u) >= 64u);
        return t == WgpuLinTier::Tile64;
    }

    static BufferBinding bind_full(BufferHandle b) noexcept {
        return BufferBinding{b, 0, 0};
    }

    void dispatch_add_inplace(BufferBinding src, BufferBinding dst, uint32_t n, float alpha = 1.0f) {
        AddInplParams p{n, 0u, alpha, 0u};
        hal.dispatch(pipe("add_inplace", wgpu_shaders::kAddInplace),
                     std::vector<BufferBinding>{src, dst}, &p, sizeof(p), grid_1d_256(n));
    }

    void dispatch_add_inplace(BufferHandle src, BufferHandle dst, uint32_t n, float alpha = 1.0f) {
        dispatch_add_inplace(bind_full(src), bind_full(dst), n, alpha);
    }

    void dispatch_matmul_f32_b(BufferHandle x, BufferHandle w, BufferBinding bias, BufferBinding y,
                               uint32_t M, uint32_t N, uint32_t K, bool has_bias, bool transpose_b,
                               BufferBinding residual = {}, bool has_residual = false,
                               WgpuLinTier tier = WgpuLinTier::Auto) {
        BufferBinding bbuf = (has_bias && bias.buf.valid()) ? bias : bind_full(hal.dummy_buffer());
        BufferBinding rbuf = (has_residual && residual.buf.valid()) ? residual : bind_full(hal.dummy_buffer());
        const uint32_t hb  = (has_bias && bias.buf.valid()) ? 1u : 0u;
        const uint32_t hr  = (has_residual && residual.buf.valid()) ? 1u : 0u;
        if (tier_use_gemv(tier, M, N) && transpose_b && (K & 3u) == 0u) {
            const uint32_t n_wg = div_ceil_u32(N, 8u);
            const uint32_t gx   = std::min<uint32_t>(n_wg, 32768u);
            const uint32_t gy   = div_ceil_u32(n_wg, gx);
            LinearExtParams p{M, N, K, hb, hr, gx, 1u, 0u};
            hal.dispatch(pipe("gemv_f32_vec4", wgpu_shaders::kGemvF32Vec4),
                         std::vector<BufferBinding>{bind_full(x), bind_full(w), bbuf, rbuf, y},
                         &p, sizeof(p), gx, gy, M);
        } else if (tier_want_tile64(tier, M, N) && transpose_b && (K & 15u) == 0u) {
            LinearExtParams p{M, N, K, hb, hr, 0u, 1u, 0u};
            hal.dispatch(pipe("gemm_f32_tiled64x64", wgpu_shaders::kGemmF32Tiled64x64),
                         std::vector<BufferBinding>{bind_full(x), bind_full(w), bbuf, rbuf, y},
                         &p, sizeof(p), div_ceil_u32(N, 64u), div_ceil_u32(M, 64u), 1u);
        } else if ((tier == WgpuLinTier::Auto) ? (M >= 4u) : (tier != WgpuLinTier::Gemv)) {
            LinearExtParams p{M, N, K, hb, hr, 0u, transpose_b ? 1u : 0u, 0u};
            hal.dispatch(pipe("gemm_f32_tiled32x64", wgpu_shaders::kGemmF32Tiled32x64),
                         std::vector<BufferBinding>{bind_full(x), bind_full(w), bbuf, rbuf, y},
                         &p, sizeof(p), div_ceil_u32(N, 64u), div_ceil_u32(M, 32u), 1u);
        } else {
            if (M == 1u) {
                const uint32_t gx = std::min<uint32_t>(N, 32768u);
                const uint32_t gy = div_ceil_u32(N, gx);
                MatmulParams p{M, N, K, hb, transpose_b ? 1u : 0u, gx, 0u, 0u};
                hal.dispatch(pipe("gemv_f32", wgpu_shaders::kGemvF32),
                             std::vector<BufferBinding>{bind_full(x), bind_full(w), bbuf, y},
                             &p, sizeof(p), gx, gy, 1u);
            } else {
                MatmulParams p{M, N, K, hb, transpose_b ? 1u : 0u, 0u, 0u, 0u};
                hal.dispatch(pipe("matmul_f32_tiled", wgpu_shaders::kMatmulF32Tiled),
                             std::vector<BufferBinding>{bind_full(x), bind_full(w), bbuf, y},
                             &p, sizeof(p), div_ceil_u32(N, 16u), div_ceil_u32(M, 16u), 1u);
            }
            if (hr != 0u) {
                dispatch_add_inplace(rbuf, y, M * N, 1.0f);
            }
        }
    }

    void dispatch_matmul_f32(BufferHandle x, BufferHandle w, BufferHandle bias, BufferHandle y,
                             uint32_t M, uint32_t N, uint32_t K, bool has_bias, bool transpose_b,
                             BufferHandle residual = {}, bool has_residual = false) {
        dispatch_matmul_f32_b(x, w, bind_full(bias), bind_full(y), M, N, K, has_bias, transpose_b,
                              bind_full(residual), has_residual);
    }

    void dispatch_linear_quant_legacy(DType dt, BufferHandle x, BufferHandle w, BufferBinding bias, BufferBinding y,
                                      uint32_t M, uint32_t N, uint32_t K, bool has_bias) {
        BufferBinding bbuf = (has_bias && bias.buf.valid()) ? bias : bind_full(hal.dummy_buffer());
        const uint32_t gx = std::min<uint32_t>(N, 32768u);
        const uint32_t gy = div_ceil_u32(N, gx);
        MatmulParams p{M, N, K, (has_bias && bias.buf.valid()) ? 1u : 0u, 1u, gx, 0u, 0u};
        PipelineHandle ph{};
        switch (dt) {
            case DType::F16:  ph = pipe("linear_f16",  wgpu_shaders::kLinearF16);  break;
            case DType::BF16: ph = pipe("linear_bf16", wgpu_shaders::kLinearBF16); break;
            case DType::Q8_0: ph = pipe("linear_q8_0", wgpu_shaders::kLinearQ8_0); break;
            case DType::Q4_0: ph = pipe("linear_q4_0", wgpu_shaders::kLinearQ4_0); break;
            case DType::Q4_K: ph = pipe("linear_q4_k", wgpu_shaders::kLinearQ4_K); break;
            case DType::Q6_K: ph = pipe("linear_q6_k", wgpu_shaders::kLinearQ6_K); break;
            default:          ph = pipe("gemv_f32",    wgpu_shaders::kGemvF32);    break;
        }
        hal.dispatch(ph, std::vector<BufferBinding>{bind_full(x), bind_full(w), bbuf, y},
                     &p, sizeof(p), gx, gy, M);
    }

    void dispatch_linear_single(const GpuWeight& w,
                                BufferHandle w_buf,
                                BufferHandle w_scales,
                                BufferHandle w_biases,
                                BufferHandle x,
                                BufferBinding bias,
                                BufferBinding residual,
                                BufferBinding y,
                                uint32_t M,
                                uint32_t N,
                                uint32_t K,
                                bool has_bias,
                                bool has_residual) {
        BufferBinding bbuf = (has_bias && bias.buf.valid()) ? bias : bind_full(hal.dummy_buffer());
        BufferBinding rbuf = (has_residual && residual.buf.valid()) ? residual : bind_full(hal.dummy_buffer());
        const uint32_t hb  = (has_bias && bias.buf.valid()) ? 1u : 0u;
        const uint32_t hr  = (has_residual && residual.buf.valid()) ? 1u : 0u;
        const WgpuLinTier tier     = active_linear_tier(M);
        const bool        use_gemv = tier_use_gemv(tier, M, N);
        const bool        want64   = tier_want_tile64(tier, M, N);

        // 1. MLX Affine 4-bit / 8-bit native kernels (including repacked Q4_1 / Q5_1)
        if (w.is_mlx_affine) {
            const uint32_t extra0 = static_cast<uint32_t>(w.mlx_group_size);
            const uint32_t extra1 = (w.row_scale_u32 << 1u) | (w.mlx_scale_is_bf16 ? 1u : 0u);
            std::vector<BufferBinding> bs{bind_full(x), bind_full(w_buf), bind_full(w_scales),
                                          bind_full(w_biases), bbuf, rbuf, y};
            if (w.mlx_bits == 8) {
                if (want64 && (K & 15u) == 0u) {
                    LinearExtParams p{M, N, K, hb, hr, 0u, extra0, extra1};
                    hal.dispatch(pipe("gemm_mlx8_tiled64x64", wgpu_shaders::kGemmMlx8Tiled64x64),
                                 bs, &p, sizeof(p), div_ceil_u32(N, 64u), div_ceil_u32(M, 64u), 1u);
                } else if (!use_gemv && (K & 31u) == 0u) {
                    LinearExtParams p{M, N, K, hb, hr, 0u, extra0, extra1};
                    hal.dispatch(pipe("gemm_mlx8_tiled32x64", wgpu_shaders::kGemmMlx8Tiled32x64),
                                 bs, &p, sizeof(p), div_ceil_u32(N, 64u), div_ceil_u32(M, 32u), 1u);
                } else {
                    const uint32_t n_wg = div_ceil_u32(N, 8u);
                    const uint32_t gx   = std::min<uint32_t>(n_wg, 32768u);
                    const uint32_t gy   = div_ceil_u32(n_wg, gx);
                    LinearExtParams p{M, N, K, hb, hr, gx, extra0, extra1};
                    hal.dispatch(pipe("gemv_mlx8_vec4", wgpu_shaders::kGemvMlx8Vec4),
                                 bs, &p, sizeof(p), gx, gy, M);
                }
                return;
            }
            if (w.mlx_bits == 4) {
                if (want64 && (K & 31u) == 0u) {
                    LinearExtParams p{M, N, K, hb, hr, 0u, extra0, extra1};
                    hal.dispatch(pipe("gemm_mlx4_tiled64x64", wgpu_shaders::kGemmMlx4Tiled64x64),
                                 bs, &p, sizeof(p), div_ceil_u32(N, 64u), div_ceil_u32(M, 64u), 1u);
                } else if (!use_gemv && (K & 31u) == 0u) {
                    LinearExtParams p{M, N, K, hb, hr, 0u, extra0, extra1};
                    hal.dispatch(pipe("gemm_mlx4_tiled32x64", wgpu_shaders::kGemmMlx4Tiled32x64),
                                 bs, &p, sizeof(p), div_ceil_u32(N, 64u), div_ceil_u32(M, 32u), 1u);
                } else {
                    const uint32_t n_wg = div_ceil_u32(N, 8u);
                    const uint32_t gx   = std::min<uint32_t>(n_wg, 32768u);
                    const uint32_t gy   = div_ceil_u32(n_wg, gx);
                    LinearExtParams p{M, N, K, hb, hr, gx, extra0, extra1};
                    hal.dispatch(pipe("gemv_mlx4_vec4", wgpu_shaders::kGemvMlx4Vec4),
                                 bs, &p, sizeof(p), gx, gy, M);
                }
                return;
            }
        }

        // 2. F32
        if (w.dtype == DType::F32) {
            dispatch_matmul_f32_b(x, w_buf, bias, y, M, N, K, has_bias, true, residual, has_residual, tier);
            return;
        }

        // 3. F16 / BF16
        if (w.dtype == DType::F16 && (K & 7u) == 0u) {
            std::vector<BufferBinding> bs{bind_full(x), bind_full(w_buf), bbuf, rbuf, y};
            if (want64 && (K & 15u) == 0u) {
                LinearExtParams p{M, N, K, hb, hr, 0u, 0u, 0u};
                hal.dispatch(pipe("gemm_f16_tiled64x64", wgpu_shaders::kGemmF16Tiled64x64),
                             bs, &p, sizeof(p), div_ceil_u32(N, 64u), div_ceil_u32(M, 64u), 1u);
            } else if (!use_gemv) {
                LinearExtParams p{M, N, K, hb, hr, 0u, 0u, 0u};
                hal.dispatch(pipe("gemm_f16_tiled32x64", wgpu_shaders::kGemmF16Tiled32x64),
                             bs, &p, sizeof(p), div_ceil_u32(N, 64u), div_ceil_u32(M, 32u), 1u);
            } else {
                const uint32_t n_wg = div_ceil_u32(N, 8u);
                const uint32_t gx   = std::min<uint32_t>(n_wg, 32768u);
                const uint32_t gy   = div_ceil_u32(n_wg, gx);
                LinearExtParams p{M, N, K, hb, hr, gx, 0u, 0u};
                hal.dispatch(pipe("gemv_f16_vec4", wgpu_shaders::kGemvF16Vec4),
                             bs, &p, sizeof(p), gx, gy, M);
            }
            return;
        }
        if (w.dtype == DType::BF16 && (K & 7u) == 0u) {
            std::vector<BufferBinding> bs{bind_full(x), bind_full(w_buf), bbuf, rbuf, y};
            if (!use_gemv) {
                LinearExtParams p{M, N, K, hb, hr, 0u, 0u, 0u};
                hal.dispatch(pipe("gemm_bf16_tiled32x64", wgpu_shaders::kGemmBF16Tiled32x64),
                             bs, &p, sizeof(p), div_ceil_u32(N, 64u), div_ceil_u32(M, 32u), 1u);
            } else {
                const uint32_t n_wg = div_ceil_u32(N, 8u);
                const uint32_t gx   = std::min<uint32_t>(n_wg, 32768u);
                const uint32_t gy   = div_ceil_u32(n_wg, gx);
                LinearExtParams p{M, N, K, hb, hr, gx, 0u, 0u};
                hal.dispatch(pipe("gemv_bf16_vec4", wgpu_shaders::kGemvBF16Vec4),
                             bs, &p, sizeof(p), gx, gy, M);
            }
            return;
        }

        // 4. Split Q8_0 / Q4_0 / Q5_0 / Q6_K + Packed Q4_K / Q5_K (all 128-bit vec4<u32> aligned!)
        if (w.dtype == DType::Q8_0 && w.is_split_quant && (K & 31u) == 0u) {
            std::vector<BufferBinding> bs{bind_full(x), bind_full(w_buf), bind_full(w_scales), bbuf, rbuf, y};
            if (want64) {
                LinearExtParams p{M, N, K, hb, hr, 0u, w.row_scale_u32, 0u};
                hal.dispatch(pipe("gemm_q8_0_tiled64x64", wgpu_shaders::kGemmQ8_0Tiled64x64),
                             bs, &p, sizeof(p), div_ceil_u32(N, 64u), div_ceil_u32(M, 64u), 1u);
            } else if (!use_gemv) {
                LinearExtParams p{M, N, K, hb, hr, 0u, w.row_scale_u32, 0u};
                hal.dispatch(pipe("gemm_q8_0_tiled32x64", wgpu_shaders::kGemmQ8_0Tiled32x64),
                             bs, &p, sizeof(p), div_ceil_u32(N, 64u), div_ceil_u32(M, 32u), 1u);
            } else {
                const uint32_t n_wg = div_ceil_u32(N, 8u);
                const uint32_t gx   = std::min<uint32_t>(n_wg, 32768u);
                const uint32_t gy   = div_ceil_u32(n_wg, gx);
                LinearExtParams p{M, N, K, hb, hr, gx, w.row_scale_u32, 0u};
                hal.dispatch(pipe("gemv_q8_0_vec4", wgpu_shaders::kGemvQ8_0Vec4),
                             bs, &p, sizeof(p), gx, gy, M);
            }
            return;
        }
        if (w.dtype == DType::Q4_0 && w.is_split_quant && (K & 31u) == 0u) {
            std::vector<BufferBinding> bs{bind_full(x), bind_full(w_buf), bind_full(w_scales), bbuf, rbuf, y};
            if (!use_gemv) {
                LinearExtParams p{M, N, K, hb, hr, 0u, w.row_scale_u32, 0u};
                hal.dispatch(pipe("gemm_q4_0_tiled32x64", wgpu_shaders::kGemmQ4_0Tiled32x64),
                             bs, &p, sizeof(p), div_ceil_u32(N, 64u), div_ceil_u32(M, 32u), 1u);
            } else {
                const uint32_t n_wg = div_ceil_u32(N, 8u);
                const uint32_t gx   = std::min<uint32_t>(n_wg, 32768u);
                const uint32_t gy   = div_ceil_u32(n_wg, gx);
                LinearExtParams p{M, N, K, hb, hr, gx, w.row_scale_u32, 0u};
                hal.dispatch(pipe("gemv_q4_0_vec4", wgpu_shaders::kGemvQ4_0Vec4),
                             bs, &p, sizeof(p), gx, gy, M);
            }
            return;
        }
        if (w.dtype == DType::Q5_0 && w.is_split_quant && (K & 31u) == 0u) {
            std::vector<BufferBinding> bs{bind_full(x), bind_full(w_buf), bind_full(w_scales), bbuf, rbuf, y};
            if (!use_gemv) {
                LinearExtParams p{M, N, K, hb, hr, 0u, w.row_scale_u32, 0u};
                hal.dispatch(pipe("gemm_q5_0_tiled32x64", wgpu_shaders::kGemmQ5_0Tiled32x64),
                             bs, &p, sizeof(p), div_ceil_u32(N, 64u), div_ceil_u32(M, 32u), 1u);
            } else {
                const uint32_t n_wg = div_ceil_u32(N, 8u);
                const uint32_t gx   = std::min<uint32_t>(n_wg, 32768u);
                const uint32_t gy   = div_ceil_u32(n_wg, gx);
                LinearExtParams p{M, N, K, hb, hr, gx, w.row_scale_u32, 0u};
                hal.dispatch(pipe("gemv_q5_0_vec4", wgpu_shaders::kGemvQ5_0Vec4),
                             bs, &p, sizeof(p), gx, gy, M);
            }
            return;
        }
        if (w.dtype == DType::Q4_K && (K & 255u) == 0u) {
            std::vector<BufferBinding> bs{bind_full(x), bind_full(w_buf), bbuf, rbuf, y};
            if (!use_gemv) {
                LinearExtParams p{M, N, K, hb, hr, 0u, 0u, 0u};
                hal.dispatch(pipe("gemm_q4_k_tiled32x64", wgpu_shaders::kGemmQ4_KTiled32x64),
                             bs, &p, sizeof(p), div_ceil_u32(N, 64u), div_ceil_u32(M, 32u), 1u);
            } else {
                const uint32_t n_wg = div_ceil_u32(N, 8u);
                const uint32_t gx   = std::min<uint32_t>(n_wg, 32768u);
                const uint32_t gy   = div_ceil_u32(n_wg, gx);
                LinearExtParams p{M, N, K, hb, hr, gx, 0u, 0u};
                hal.dispatch(pipe("gemv_q4_k_vec4", wgpu_shaders::kGemvQ4_KVec4),
                             bs, &p, sizeof(p), gx, gy, M);
            }
            return;
        }
        if (w.dtype == DType::Q5_K && (K & 255u) == 0u) {
            std::vector<BufferBinding> bs{bind_full(x), bind_full(w_buf), bbuf, rbuf, y};
            if (!use_gemv) {
                LinearExtParams p{M, N, K, hb, hr, 0u, 0u, 0u};
                hal.dispatch(pipe("gemm_q5_k_tiled32x64", wgpu_shaders::kGemmQ5_KTiled32x64),
                             bs, &p, sizeof(p), div_ceil_u32(N, 64u), div_ceil_u32(M, 32u), 1u);
            } else {
                const uint32_t n_wg = div_ceil_u32(N, 8u);
                const uint32_t gx   = std::min<uint32_t>(n_wg, 32768u);
                const uint32_t gy   = div_ceil_u32(n_wg, gx);
                LinearExtParams p{M, N, K, hb, hr, gx, 0u, 0u};
                hal.dispatch(pipe("gemv_q5_k_vec4", wgpu_shaders::kGemvQ5_KVec4),
                             bs, &p, sizeof(p), gx, gy, M);
            }
            return;
        }
        if (w.dtype == DType::Q6_K && w.is_split_quant && (K & 255u) == 0u) {
            std::vector<BufferBinding> bs{bind_full(x), bind_full(w_buf), bind_full(w_scales), bbuf, rbuf, y};
            if (!use_gemv) {
                LinearExtParams p{M, N, K, hb, hr, 0u, w.row_scale_u32, 0u};
                hal.dispatch(pipe("gemm_q6_k_tiled32x64", wgpu_shaders::kGemmQ6_KTiled32x64),
                             bs, &p, sizeof(p), div_ceil_u32(N, 64u), div_ceil_u32(M, 32u), 1u);
            } else {
                const uint32_t n_wg = div_ceil_u32(N, 8u);
                const uint32_t gx   = std::min<uint32_t>(n_wg, 32768u);
                const uint32_t gy   = div_ceil_u32(n_wg, gx);
                LinearExtParams p{M, N, K, hb, hr, gx, w.row_scale_u32, 0u};
                hal.dispatch(pipe("gemv_q6_k_vec4", wgpu_shaders::kGemvQ6_KVec4),
                             bs, &p, sizeof(p), gx, gy, M);
            }
            return;
        }
        if (w.dtype == DType::Q2_K && w.is_split_quant && (K & 255u) == 0u) {
            std::vector<BufferBinding> bs{bind_full(x), bind_full(w_buf), bind_full(w_scales), bbuf, rbuf, y};
            if (!use_gemv) {
                LinearExtParams p{M, N, K, hb, hr, 0u, w.row_scale_u32, 0u};
                hal.dispatch(pipe("gemm_q2_k_tiled32x64", wgpu_shaders::kGemmQ2_KTiled32x64),
                             bs, &p, sizeof(p), div_ceil_u32(N, 64u), div_ceil_u32(M, 32u), 1u);
            } else {
                const uint32_t n_wg = div_ceil_u32(N, 8u);
                const uint32_t gx   = std::min<uint32_t>(n_wg, 32768u);
                const uint32_t gy   = div_ceil_u32(n_wg, gx);
                LinearExtParams p{M, N, K, hb, hr, gx, w.row_scale_u32, 0u};
                hal.dispatch(pipe("gemv_q2_k_vec4", wgpu_shaders::kGemvQ2_KVec4),
                             bs, &p, sizeof(p), gx, gy, M);
            }
            return;
        }
        if (w.dtype == DType::Q3_K && w.is_split_quant && (K & 255u) == 0u) {
            std::vector<BufferBinding> bs{bind_full(x), bind_full(w_buf), bind_full(w_scales), bbuf, rbuf, y};
            if (!use_gemv) {
                LinearExtParams p{M, N, K, hb, hr, 0u, w.row_scale_u32, 0u};
                hal.dispatch(pipe("gemm_q3_k_tiled32x64", wgpu_shaders::kGemmQ3_KTiled32x64),
                             bs, &p, sizeof(p), div_ceil_u32(N, 64u), div_ceil_u32(M, 32u), 1u);
            } else {
                const uint32_t n_wg = div_ceil_u32(N, 8u);
                const uint32_t gx   = std::min<uint32_t>(n_wg, 32768u);
                const uint32_t gy   = div_ceil_u32(n_wg, gx);
                LinearExtParams p{M, N, K, hb, hr, gx, w.row_scale_u32, 0u};
                hal.dispatch(pipe("gemv_q3_k_vec4", wgpu_shaders::kGemvQ3_KVec4),
                             bs, &p, sizeof(p), gx, gy, M);
            }
            return;
        }
        if (w.dtype == DType::IQ4_NL && w.is_split_quant && (K & 31u) == 0u) {
            std::vector<BufferBinding> bs{bind_full(x), bind_full(w_buf), bind_full(w_scales), bbuf, rbuf, y};
            if (!use_gemv) {
                LinearExtParams p{M, N, K, hb, hr, 0u, w.row_scale_u32, 0u};
                hal.dispatch(pipe("gemm_iq4_nl_tiled32x64", wgpu_shaders::kGemmIQ4_NLTiled32x64),
                             bs, &p, sizeof(p), div_ceil_u32(N, 64u), div_ceil_u32(M, 32u), 1u);
            } else {
                const uint32_t n_wg = div_ceil_u32(N, 8u);
                const uint32_t gx   = std::min<uint32_t>(n_wg, 32768u);
                const uint32_t gy   = div_ceil_u32(n_wg, gx);
                LinearExtParams p{M, N, K, hb, hr, gx, w.row_scale_u32, 0u};
                hal.dispatch(pipe("gemv_iq4_nl_vec4", wgpu_shaders::kGemvIQ4_NLVec4),
                             bs, &p, sizeof(p), gx, gy, M);
            }
            return;
        }
        if (w.dtype == DType::IQ4_XS && w.is_split_quant && (K & 255u) == 0u) {
            std::vector<BufferBinding> bs{bind_full(x), bind_full(w_buf), bind_full(w_scales), bbuf, rbuf, y};
            if (!use_gemv) {
                LinearExtParams p{M, N, K, hb, hr, 0u, w.row_scale_u32, 0u};
                hal.dispatch(pipe("gemm_iq4_xs_tiled32x64", wgpu_shaders::kGemmIQ4_XSTiled32x64),
                             bs, &p, sizeof(p), div_ceil_u32(N, 64u), div_ceil_u32(M, 32u), 1u);
            } else {
                const uint32_t n_wg = div_ceil_u32(N, 8u);
                const uint32_t gx   = std::min<uint32_t>(n_wg, 32768u);
                const uint32_t gy   = div_ceil_u32(n_wg, gx);
                LinearExtParams p{M, N, K, hb, hr, gx, w.row_scale_u32, 0u};
                hal.dispatch(pipe("gemv_iq4_xs_vec4", wgpu_shaders::kGemvIQ4_XSVec4),
                             bs, &p, sizeof(p), gx, gy, M);
            }
            return;
        }

        // Legacy fallback for unaligned K
        dispatch_linear_quant_legacy(w.dtype, x, w_buf, bias, y, M, N, K, has_bias);
        if (hr != 0u) {
            dispatch_add_inplace(rbuf, y, M * N, 1.0f);
        }
    }

    void dispatch_linear_ex(const GpuWeight& w,
                            BufferHandle x,
                            BufferHandle bias,
                            BufferHandle residual,
                            BufferHandle y,
                            uint32_t M,
                            uint32_t N,
                            uint32_t K,
                            bool has_bias,
                            bool has_residual) {
        if (w.shards.empty()) {
            dispatch_linear_single(w, w.buf, w.scales_buf, w.biases_buf, x,
                                   bind_full(bias), bind_full(residual), bind_full(y),
                                   M, N, K, has_bias, has_residual);
            return;
        }

        const bool b_valid = has_bias && bias.valid();
        const bool r_valid = has_residual && residual.valid();
        if (M == 1u) {
            // Zero-copy, zero-scratch direct slice into y[0..N), bias[0..N), residual[0..N)
            // Every shard.row_start is a multiple of 64 -> row_start * 4 is a multiple of 256 B alignment!
            for (const auto& sh : w.shards) {
                const size_t off_b = static_cast<size_t>(sh.row_start) * sizeof(float);
                const size_t sz_b  = static_cast<size_t>(sh.rows) * sizeof(float);
                BufferBinding bb = b_valid ? BufferBinding{bias, off_b, sz_b} : bind_full(hal.dummy_buffer());
                BufferBinding rb = r_valid ? BufferBinding{residual, off_b, sz_b} : bind_full(hal.dummy_buffer());
                BufferBinding yb{y, off_b, sz_b};
                dispatch_linear_single(w, sh.buf, sh.scales_buf, sh.biases_buf, x,
                                       bb, rb, yb, 1u, static_cast<uint32_t>(sh.rows), K, b_valid, r_valid);
            }
            return;
        }

        // M > 1: dispatch each shard into [M, max_shard_rows] scratch and paste into y[M, N] via kPasteCols
        int max_sh_rows = 0;
        for (const auto& sh : w.shards) max_sh_rows = std::max(max_sh_rows, sh.rows);
        GpuTensor tmp = alloc_tensor(max_sh_rows, static_cast<int>(M));
        BufferHandle rbuf = r_valid ? residual : hal.dummy_buffer();
        for (const auto& sh : w.shards) {
            const size_t off_b = static_cast<size_t>(sh.row_start) * sizeof(float);
            const size_t sz_b  = static_cast<size_t>(sh.rows) * sizeof(float);
            BufferBinding bb = b_valid ? BufferBinding{bias, off_b, sz_b} : bind_full(hal.dummy_buffer());
            dispatch_linear_single(w, sh.buf, sh.scales_buf, sh.biases_buf, x,
                                   bb, bind_full(hal.dummy_buffer()), bind_full(tmp.buf),
                                   M, static_cast<uint32_t>(sh.rows), K, b_valid, false);
            PasteColsParams pp{M, N, static_cast<uint32_t>(sh.row_start), static_cast<uint32_t>(sh.rows),
                               r_valid ? 1u : 0u, 0u, 0u, 0u};
            hal.dispatch(pipe("paste_cols", wgpu_shaders::kPasteCols),
                         {tmp.buf, rbuf, y}, &pp, sizeof(pp),
                         grid_1d_256(M * static_cast<uint32_t>(sh.rows)));
        }
    }

    void dispatch_argmax(BufferHandle logits_buf, uint32_t offset, uint32_t len, BufferHandle out_idx_buf) {
        if (len > 4096u) {
            constexpr uint32_t kWg = 64u;
            ArgmaxStageParams ap{offset, len, kWg, 0u};
            hal.dispatch(pipe("argmax_stage1", wgpu_shaders::kArgmaxStage1),
                         {logits_buf, d_argmax_val, d_argmax_idx}, &ap, sizeof(ap), kWg, 1u, 1u);
            hal.dispatch(pipe("argmax_stage2", wgpu_shaders::kArgmaxStage2),
                         {d_argmax_val, d_argmax_idx, out_idx_buf}, &ap, sizeof(ap), 1u, 1u, 1u);
        } else {
            ArgmaxParams ap{offset, len, 0u, 0u};
            hal.dispatch(pipe("argmax", wgpu_shaders::kArgmax),
                         {logits_buf, out_idx_buf}, &ap, sizeof(ap), 1u, 1u, 1u);
        }
    }

    // Upload a single RawTensorData (GGUF / Safetensors / MLX Affine / Llama2C) directly to GPU
    // with 16-byte aligned split quantized buffers, lossless Q4_1/Q5_1/Q5_0/Q5_K kernels,
    // and automatic row-sharding (<= 64 MiB per GPUBuffer, never allocating monolithic >64 MiB buffers!).
    bool upload_raw_tensor(const io::RawTensorData& td, TensorShapeMap& out_weight_shapes) {
        if (td.name.empty() || td.dims.empty()) return false;
        GpuWeight gw;
        gw.name = td.name;
        gw.dims = td.dims;
        int64_t numel64 = 1;
        for (int64_t d : td.dims) numel64 *= d;
        gw.numel = static_cast<size_t>(std::max<int64_t>(0, numel64));

        if (td.dims.size() == 1) {
            gw.cols = static_cast<int>(td.dims[0]);
            gw.rows = 1;
        } else if (td.dims.size() == 2) {
            gw.cols = static_cast<int>(td.dims[0]);
            gw.rows = static_cast<int>(td.dims[1]);
        } else if (td.dims.size() == 3) {
            gw.cols = static_cast<int>(td.dims[0] * td.dims[1]);
            gw.rows = static_cast<int>(td.dims[2]);
        } else if (td.dims.size() == 4) {
            gw.cols = static_cast<int>(td.dims[0] * td.dims[1] * td.dims[2]);
            gw.rows = static_cast<int>(td.dims[3]);
        } else if (td.dims.size() == 5) {
            gw.cols = static_cast<int>(td.dims[0] * td.dims[1] * td.dims[2] * td.dims[3]);
            gw.rows = static_cast<int>(td.dims[4]);
        } else {
            return false;
        }

        const size_t K = static_cast<size_t>(gw.cols);
        const size_t N = static_cast<size_t>(gw.rows);

        auto cleanup_partial = [&]() {
            hal.destroy_buffer(gw.buf);
            hal.destroy_buffer(gw.scales_buf);
            hal.destroy_buffer(gw.biases_buf);
            for (auto& sh : gw.shards) {
                hal.destroy_buffer(sh.buf);
                hal.destroy_buffer(sh.scales_buf);
                hal.destroy_buffer(sh.biases_buf);
            }
            gw.shards.clear();
        };

        // Helper to upload a contiguous row-major single-buffer weight (with optional auto row-sharding)
        auto upload_contiguous_2d = [&](const uint8_t* src_ptr, size_t total_bytes, size_t row_bytes) -> bool {
            const size_t rps = (td.dims.size() == 2 && N > 0 && row_bytes > 0)
                                   ? compute_rows_per_shard(N, row_bytes, 0u)
                                   : N;
            if (rps < N) {
                for (size_t r0 = 0; r0 < N; r0 += rps) {
                    const size_t rc = std::min(rps, N - r0);
                    const size_t sb = rc * row_bytes;
                    GpuWeightShard sh;
                    sh.row_start = static_cast<int>(r0);
                    sh.rows      = static_cast<int>(rc);
                    sh.qs_bytes  = sb;
                    sh.buf       = hal.create_buffer(align_up_16(std::max<size_t>(16u, sb)),
                                                     wgpu_hal::BUF_DEFAULT, td.name.c_str());
                    if (!sh.buf.valid() || (sb > 0 && !hal.write_buffer(sh.buf, src_ptr + r0 * row_bytes, sb, 0))) {
                        cleanup_partial();
                        return false;
                    }
                    gw.shards.push_back(sh);
                }
                return true;
            }
            gw.buf = hal.create_buffer(align_up_16(std::max<size_t>(16u, total_bytes)),
                                       wgpu_hal::BUF_DEFAULT, td.name.c_str());
            if (!gw.buf.valid() || (total_bytes > 0 && !hal.write_buffer(gw.buf, src_ptr, total_bytes, 0))) {
                cleanup_partial();
                return false;
            }
            return true;
        };

        // Path A: Native MLX Affine 4-bit / 8-bit quantized 2D weight
        if (td.mlx_affine.enabled) {
            const int bits = td.mlx_affine.bits;
            const int gs   = td.mlx_affine.group_size;
            const size_t k_align = (bits == 4) ? 32u : 16u;
            const bool can_native_mlx =
                (td.dims.size() == 2) &&
                (bits == 4 || bits == 8) &&
                (gs >= static_cast<int>(k_align)) &&
                ((gs % static_cast<int>(k_align)) == 0) &&
                ((K % k_align) == 0u) &&
                ((K % static_cast<size_t>(gs)) == 0u) &&
                !td.bytes.empty() &&
                !td.mlx_affine.scales.empty() &&
                !td.mlx_affine.biases.empty();
            if (can_native_mlx) {
                const size_t n_groups     = K / static_cast<size_t>(gs);
                const uint32_t row_sc     = static_cast<uint32_t>((n_groups + 1u) / 2u);
                const size_t row_qs_bytes = (bits == 4) ? (K / 2u) : K;
                const size_t row_sc_bytes = static_cast<size_t>(row_sc) * sizeof(uint32_t);
                const DType  sdt          = td.mlx_affine.scale_dtype;
                const bool   direct_half  = ((sdt == DType::BF16 || sdt == DType::F16) && ((n_groups & 1u) == 0u) &&
                                             td.mlx_affine.scales.size() >= N * row_sc_bytes &&
                                             td.mlx_affine.biases.size() >= N * row_sc_bytes);
                gw.mlx_scale_is_bf16 = (sdt == DType::BF16);

                auto read_h16 = [&](const std::vector<uint8_t>& src, size_t idx) -> uint16_t {
                    if (sdt == DType::F32) {
                        float v = 0.0f;
                        std::memcpy(&v, src.data() + idx * 4u, 4u);
                        return fp32_to_fp16(v);
                    }
                    return static_cast<uint16_t>(src[idx * 2u]) |
                           (static_cast<uint16_t>(src[idx * 2u + 1u]) << 8);
                };

                auto upload_mlx_slice = [&](size_t r0, size_t rc,
                                            BufferHandle& out_qs, BufferHandle& out_sc, BufferHandle& out_bi) -> bool {
                    const size_t q_b = rc * row_qs_bytes;
                    const size_t s_b = rc * row_sc_bytes;
                    out_qs = hal.create_buffer(align_up_16(std::max<size_t>(16u, q_b)), wgpu_hal::BUF_DEFAULT, td.name.c_str());
                    out_sc = hal.create_buffer(align_up_16(std::max<size_t>(16u, s_b)), wgpu_hal::BUF_DEFAULT, "llmoo_mlx_sc");
                    out_bi = hal.create_buffer(align_up_16(std::max<size_t>(16u, s_b)), wgpu_hal::BUF_DEFAULT, "llmoo_mlx_bi");
                    if (!out_qs.valid() || !out_sc.valid() || !out_bi.valid()) return false;
                    if (q_b > 0 && !hal.write_buffer(out_qs, td.bytes.data() + r0 * row_qs_bytes, q_b, 0)) return false;
                    if (direct_half) {
                        if (s_b > 0 && (!hal.write_buffer(out_sc, td.mlx_affine.scales.data() + r0 * row_sc_bytes, s_b, 0) ||
                                        !hal.write_buffer(out_bi, td.mlx_affine.biases.data() + r0 * row_sc_bytes, s_b, 0))) {
                            return false;
                        }
                    } else {
                        std::vector<uint32_t> sc_u32(rc * static_cast<size_t>(row_sc), 0u);
                        std::vector<uint32_t> bi_u32(rc * static_cast<size_t>(row_sc), 0u);
                        for (size_t rr = 0; rr < rc; ++rr) {
                            const size_t r = r0 + rr;
                            for (size_t g = 0; g < n_groups; g += 2u) {
                                const uint16_t s0 = read_h16(td.mlx_affine.scales, r * n_groups + g);
                                const uint16_t s1 = (g + 1u < n_groups) ? read_h16(td.mlx_affine.scales, r * n_groups + g + 1u) : 0u;
                                const uint16_t b0 = read_h16(td.mlx_affine.biases, r * n_groups + g);
                                const uint16_t b1 = (g + 1u < n_groups) ? read_h16(td.mlx_affine.biases, r * n_groups + g + 1u) : 0u;
                                sc_u32[rr * row_sc + (g >> 1u)] = static_cast<uint32_t>(s0) | (static_cast<uint32_t>(s1) << 16);
                                bi_u32[rr * row_sc + (g >> 1u)] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                            }
                        }
                        if (s_b > 0 && (!hal.write_buffer(out_sc, sc_u32.data(), s_b, 0) ||
                                        !hal.write_buffer(out_bi, bi_u32.data(), s_b, 0))) {
                            return false;
                        }
                    }
                    return true;
                };

                const size_t rps = compute_rows_per_shard(N, row_qs_bytes, row_sc_bytes);
                if (rps < N) {
                    for (size_t r0 = 0; r0 < N; r0 += rps) {
                        const size_t rc = std::min(rps, N - r0);
                        GpuWeightShard sh;
                        sh.row_start = static_cast<int>(r0);
                        sh.rows      = static_cast<int>(rc);
                        sh.qs_bytes  = rc * row_qs_bytes;
                        if (!upload_mlx_slice(r0, rc, sh.buf, sh.scales_buf, sh.biases_buf)) {
                            cleanup_partial();
                            return false;
                        }
                        gw.shards.push_back(sh);
                    }
                } else {
                    if (!upload_mlx_slice(0, N, gw.buf, gw.scales_buf, gw.biases_buf)) {
                        cleanup_partial();
                        return false;
                    }
                }

                gw.dtype          = (bits <= 4) ? DType::Q4_0 : DType::Q8_0;
                gw.qs_bytes       = td.bytes.size();
                gw.raw_bytes      = td.bytes.size() + td.mlx_affine.scales.size() + td.mlx_affine.biases.size();
                gw.row_scale_u32  = row_sc;
                gw.is_mlx_affine  = true;
                gw.mlx_bits       = bits;
                gw.mlx_group_size = gs;

                out_weight_shapes[td.name] = TensorShape{td.dims, gw.dtype, gw.raw_bytes};
                weight_order.push_back(td.name);
                weights[td.name] = std::move(gw);
                return true;
            }
            // Fallback for non-standard MLX affine shapes: decode to F32
            std::vector<float> f32_tmp;
            std::string dec_err;
            if (!io::decode_tensor_f32(td, f32_tmp, &dec_err)) return false;
            gw.dtype     = DType::F32;
            gw.qs_bytes  = f32_tmp.size() * sizeof(float);
            gw.raw_bytes = gw.qs_bytes;
            if (!upload_contiguous_2d(reinterpret_cast<const uint8_t*>(f32_tmp.data()),
                                      gw.raw_bytes, K * sizeof(float))) {
                return false;
            }
            out_weight_shapes[td.name] = TensorShape{td.dims, gw.dtype, gw.raw_bytes};
            weight_order.push_back(td.name);
            weights[td.name] = std::move(gw);
            return true;
        }

        const size_t expected_bytes = !td.bytes.empty() ? td.bytes.size() : dtype_nbytes(td.dtype, gw.numel);
        const uint8_t* raw_ptr = td.bytes.empty() ? nullptr : td.bytes.data();

        // Path A2: GGUF Q4_1 (20 B/blk) -> lossless repack into MLX Affine 4-bit group_size=32 f16
        if (td.dims.size() == 2 && raw_ptr != nullptr && td.dtype == DType::Q4_1 && (K % 32u) == 0u) {
            const size_t   n_blk        = K / 32u;
            const uint32_t row_sc       = static_cast<uint32_t>((n_blk + 1u) / 2u);
            const size_t   row_qs_bytes = n_blk * 16u;
            const size_t   row_sc_bytes = static_cast<size_t>(row_sc) * sizeof(uint32_t);
            const size_t   rps          = compute_rows_per_shard(N, row_qs_bytes, row_sc_bytes);

            auto upload_q4_1_slice = [&](size_t r0, size_t rc,
                                         BufferHandle& out_qs, BufferHandle& out_sc, BufferHandle& out_bi) -> bool {
                std::vector<uint32_t> qs_u32(rc * n_blk * 4u, 0u);
                std::vector<uint32_t> sc_u32(rc * static_cast<size_t>(row_sc), 0u);
                std::vector<uint32_t> bi_u32(rc * static_cast<size_t>(row_sc), 0u);
                for (size_t rr = 0; rr < rc; ++rr) {
                    const uint8_t* row_src = raw_ptr + (r0 + rr) * n_blk * 20u;
                    uint32_t*      row_q   = qs_u32.data() + rr * n_blk * 4u;
                    uint32_t*      row_s   = sc_u32.data() + rr * row_sc;
                    uint32_t*      row_m   = bi_u32.data() + rr * row_sc;
                    for (size_t b = 0; b < n_blk; ++b) {
                        const uint8_t* bp  = row_src + b * 20u;
                        const uint16_t d16 = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                        const uint16_t m16 = static_cast<uint16_t>(bp[2]) | (static_cast<uint16_t>(bp[3]) << 8);
                        const uint8_t* qs  = bp + 4u;
                        uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                        for (uint32_t i = 0; i < 8u; ++i) {
                            w0 |= static_cast<uint32_t>(qs[i] & 0x0Fu) << (i * 4u);
                            w1 |= static_cast<uint32_t>(qs[i + 8u] & 0x0Fu) << (i * 4u);
                            w2 |= static_cast<uint32_t>(qs[i] >> 4u) << (i * 4u);
                            w3 |= static_cast<uint32_t>(qs[i + 8u] >> 4u) << (i * 4u);
                        }
                        row_q[b * 4u + 0u] = w0;
                        row_q[b * 4u + 1u] = w1;
                        row_q[b * 4u + 2u] = w2;
                        row_q[b * 4u + 3u] = w3;
                        if ((b & 1u) == 0u) {
                            row_s[b >> 1u] = static_cast<uint32_t>(d16);
                            row_m[b >> 1u] = static_cast<uint32_t>(m16);
                        } else {
                            row_s[b >> 1u] |= (static_cast<uint32_t>(d16) << 16);
                            row_m[b >> 1u] |= (static_cast<uint32_t>(m16) << 16);
                        }
                    }
                }
                const size_t q_b = rc * row_qs_bytes;
                const size_t s_b = rc * row_sc_bytes;
                out_qs = hal.create_buffer(align_up_16(std::max<size_t>(16u, q_b)), wgpu_hal::BUF_DEFAULT, td.name.c_str());
                out_sc = hal.create_buffer(align_up_16(std::max<size_t>(16u, s_b)), wgpu_hal::BUF_DEFAULT, "llmoo_q4_1_sc");
                out_bi = hal.create_buffer(align_up_16(std::max<size_t>(16u, s_b)), wgpu_hal::BUF_DEFAULT, "llmoo_q4_1_bi");
                return out_qs.valid() && out_sc.valid() && out_bi.valid() &&
                       (q_b == 0 || hal.write_buffer(out_qs, qs_u32.data(), q_b, 0)) &&
                       (s_b == 0 || hal.write_buffer(out_sc, sc_u32.data(), s_b, 0)) &&
                       (s_b == 0 || hal.write_buffer(out_bi, bi_u32.data(), s_b, 0));
            };

            if (rps < N) {
                for (size_t r0 = 0; r0 < N; r0 += rps) {
                    const size_t rc = std::min(rps, N - r0);
                    GpuWeightShard sh;
                    sh.row_start = static_cast<int>(r0);
                    sh.rows      = static_cast<int>(rc);
                    sh.qs_bytes  = rc * row_qs_bytes;
                    if (!upload_q4_1_slice(r0, rc, sh.buf, sh.scales_buf, sh.biases_buf)) {
                        cleanup_partial();
                        return false;
                    }
                    gw.shards.push_back(sh);
                }
            } else {
                if (!upload_q4_1_slice(0, N, gw.buf, gw.scales_buf, gw.biases_buf)) {
                    cleanup_partial();
                    return false;
                }
            }

            gw.dtype             = DType::Q4_1;
            gw.raw_bytes         = expected_bytes;
            gw.qs_bytes          = N * row_qs_bytes;
            gw.row_scale_u32     = row_sc;
            gw.is_mlx_affine     = true;
            gw.mlx_bits          = 4;
            gw.mlx_group_size    = 32;
            gw.mlx_scale_is_bf16 = false;
            out_weight_shapes[td.name] = TensorShape{td.dims, gw.dtype, gw.raw_bytes};
            weight_order.push_back(td.name);
            weights[td.name] = std::move(gw);
            return true;
        }

        // Path A3: GGUF Q5_1 (24 B/blk) -> lossless repack into MLX Affine 8-bit group_size=32 f16
        // (q5 in [0..31] stored exactly as uint8, scale=d f16, bias=m f16 -> ~1.125 B/elem vs 4 B F32!)
        if (td.dims.size() == 2 && raw_ptr != nullptr && td.dtype == DType::Q5_1 && (K % 32u) == 0u) {
            const size_t   n_blk        = K / 32u;
            const uint32_t row_sc       = static_cast<uint32_t>((n_blk + 1u) / 2u);
            const size_t   row_qs_bytes = K;
            const size_t   row_sc_bytes = static_cast<size_t>(row_sc) * sizeof(uint32_t);
            const size_t   rps          = compute_rows_per_shard(N, row_qs_bytes, row_sc_bytes);

            auto upload_q5_1_slice = [&](size_t r0, size_t rc,
                                         BufferHandle& out_qs, BufferHandle& out_sc, BufferHandle& out_bi) -> bool {
                std::vector<uint8_t>  qs_u8(rc * row_qs_bytes, 0u);
                std::vector<uint32_t> sc_u32(rc * static_cast<size_t>(row_sc), 0u);
                std::vector<uint32_t> bi_u32(rc * static_cast<size_t>(row_sc), 0u);
                for (size_t rr = 0; rr < rc; ++rr) {
                    const uint8_t* row_src = raw_ptr + (r0 + rr) * n_blk * 24u;
                    uint8_t*       row_q   = qs_u8.data() + rr * row_qs_bytes;
                    uint32_t*      row_s   = sc_u32.data() + rr * row_sc;
                    uint32_t*      row_m   = bi_u32.data() + rr * row_sc;
                    for (size_t b = 0; b < n_blk; ++b) {
                        const uint8_t* bp  = row_src + b * 24u;
                        const uint16_t d16 = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                        const uint16_t m16 = static_cast<uint16_t>(bp[2]) | (static_cast<uint16_t>(bp[3]) << 8);
                        uint32_t qh = 0u;
                        std::memcpy(&qh, bp + 4u, 4u);
                        const uint8_t* qs = bp + 8u;
                        uint8_t* dst = row_q + b * 32u;
                        for (uint32_t j = 0; j < 16u; ++j) {
                            dst[j]       = static_cast<uint8_t>((qs[j] & 0x0Fu) | (((qh >> j) & 1u) << 4u));
                            dst[j + 16u] = static_cast<uint8_t>((qs[j] >> 4u)   | (((qh >> (j + 16u)) & 1u) << 4u));
                        }
                        if ((b & 1u) == 0u) {
                            row_s[b >> 1u] = static_cast<uint32_t>(d16);
                            row_m[b >> 1u] = static_cast<uint32_t>(m16);
                        } else {
                            row_s[b >> 1u] |= (static_cast<uint32_t>(d16) << 16);
                            row_m[b >> 1u] |= (static_cast<uint32_t>(m16) << 16);
                        }
                    }
                }
                const size_t q_b = rc * row_qs_bytes;
                const size_t s_b = rc * row_sc_bytes;
                out_qs = hal.create_buffer(align_up_16(std::max<size_t>(16u, q_b)), wgpu_hal::BUF_DEFAULT, td.name.c_str());
                out_sc = hal.create_buffer(align_up_16(std::max<size_t>(16u, s_b)), wgpu_hal::BUF_DEFAULT, "llmoo_q5_1_sc");
                out_bi = hal.create_buffer(align_up_16(std::max<size_t>(16u, s_b)), wgpu_hal::BUF_DEFAULT, "llmoo_q5_1_bi");
                return out_qs.valid() && out_sc.valid() && out_bi.valid() &&
                       (q_b == 0 || hal.write_buffer(out_qs, qs_u8.data(), q_b, 0)) &&
                       (s_b == 0 || hal.write_buffer(out_sc, sc_u32.data(), s_b, 0)) &&
                       (s_b == 0 || hal.write_buffer(out_bi, bi_u32.data(), s_b, 0));
            };

            if (rps < N) {
                for (size_t r0 = 0; r0 < N; r0 += rps) {
                    const size_t rc = std::min(rps, N - r0);
                    GpuWeightShard sh;
                    sh.row_start = static_cast<int>(r0);
                    sh.rows      = static_cast<int>(rc);
                    sh.qs_bytes  = rc * row_qs_bytes;
                    if (!upload_q5_1_slice(r0, rc, sh.buf, sh.scales_buf, sh.biases_buf)) {
                        cleanup_partial();
                        return false;
                    }
                    gw.shards.push_back(sh);
                }
            } else {
                if (!upload_q5_1_slice(0, N, gw.buf, gw.scales_buf, gw.biases_buf)) {
                    cleanup_partial();
                    return false;
                }
            }

            gw.dtype             = DType::Q5_1;
            gw.raw_bytes         = expected_bytes;
            gw.qs_bytes          = N * row_qs_bytes;
            gw.row_scale_u32     = row_sc;
            gw.is_mlx_affine     = true;
            gw.mlx_bits          = 8;
            gw.mlx_group_size    = 32;
            gw.mlx_scale_is_bf16 = false;
            out_weight_shapes[td.name] = TensorShape{td.dims, gw.dtype, gw.raw_bytes};
            weight_order.push_back(td.name);
            weights[td.name] = std::move(gw);
            return true;
        }

        // Path B: 16-byte-aligned Split Q8_0 / Q4_0 / Q5_0 / Q6_K / Q2_K / Q3_K / IQ4_NL / IQ4_XS (lossless, auto row-sharded!)
        if (td.dims.size() == 2 && raw_ptr != nullptr &&
            ((td.dtype == DType::Q8_0   && (K % 32u)  == 0u) ||
             (td.dtype == DType::Q4_0   && (K % 32u)  == 0u) ||
             (td.dtype == DType::Q5_0   && (K % 32u)  == 0u) ||
             (td.dtype == DType::IQ4_NL && (K % 32u)  == 0u) ||
             (td.dtype == DType::Q2_K   && (K % 256u) == 0u) ||
             (td.dtype == DType::Q3_K   && (K % 256u) == 0u) ||
             (td.dtype == DType::Q6_K   && (K % 256u) == 0u) ||
             (td.dtype == DType::IQ4_XS && (K % 256u) == 0u))) {
            const bool   is_q5_0    = (td.dtype == DType::Q5_0);
            const bool   is_q2_k    = (td.dtype == DType::Q2_K);
            const bool   is_q3_k    = (td.dtype == DType::Q3_K);
            const bool   is_iq4_xs  = (td.dtype == DType::IQ4_XS);
            const size_t blk_elems  = dtype_block_elems(td.dtype);
            const size_t blk_stride = dtype_block_bytes(td.dtype);
            const size_t qs_per_blk = (td.dtype == DType::Q8_0)   ? 32u
                                    : (td.dtype == DType::Q6_K)   ? 208u
                                    : (td.dtype == DType::Q2_K)   ? 80u
                                    : (td.dtype == DType::Q3_K)   ? 96u
                                    : (td.dtype == DType::IQ4_XS) ? 128u : 16u;
            const size_t d_off      = (td.dtype == DType::Q6_K) ? 208u : 0u;
            const size_t qs_off     = (td.dtype == DType::Q6_K || is_q2_k || is_q3_k) ? 0u
                                    : (is_iq4_xs ? 8u : (is_q5_0 ? 6u : 2u));
            const size_t n_blk      = K / blk_elems;
            const uint32_t row_sc   = is_q5_0   ? static_cast<uint32_t>(n_blk + ((n_blk + 1u) / 2u))
                                    : is_q2_k   ? static_cast<uint32_t>(n_blk)
                                    : is_q3_k   ? static_cast<uint32_t>(n_blk * 4u)
                                    : is_iq4_xs ? static_cast<uint32_t>(n_blk * 2u)
                                                : static_cast<uint32_t>((n_blk + 1u) / 2u);
            const size_t row_qs_bytes = n_blk * qs_per_blk;
            const size_t row_sc_bytes = static_cast<size_t>(row_sc) * sizeof(uint32_t);
            const size_t rps          = compute_rows_per_shard(N, row_qs_bytes, row_sc_bytes);

            auto upload_split_slice = [&](size_t r0, size_t rc,
                                          BufferHandle& out_qs, BufferHandle& out_sc) -> bool {
                const size_t qs_sz = rc * row_qs_bytes;
                const size_t sc_sz = rc * row_sc_bytes;
                std::vector<uint8_t>  qs_buf_host(qs_sz);
                std::vector<uint32_t> sc_buf_host(rc * static_cast<size_t>(row_sc), 0u);
                for (size_t rr = 0; rr < rc; ++rr) {
                    const uint8_t* row_src = raw_ptr + (r0 + rr) * n_blk * blk_stride;
                    uint8_t*       row_qs  = qs_buf_host.data() + rr * row_qs_bytes;
                    uint32_t*      row_s   = sc_buf_host.data() + rr * row_sc;
                    for (size_t b = 0; b < n_blk; ++b) {
                        const uint8_t* bp = row_src + b * blk_stride;
                        std::memcpy(row_qs + b * qs_per_blk, bp + qs_off, qs_per_blk);
                        if (is_q2_k) {
                            uint32_t dm = 0u;
                            std::memcpy(&dm, bp + 80u, 4u);
                            row_s[b] = dm;
                        } else if (is_q3_k) {
                            std::memcpy(row_s + b * 4u, bp + 96u, 12u);
                            const uint16_t d16 = static_cast<uint16_t>(bp[108u]) |
                                                 (static_cast<uint16_t>(bp[109u]) << 8);
                            row_s[b * 4u + 3u] = static_cast<uint32_t>(d16);
                        } else if (is_iq4_xs) {
                            std::memcpy(row_s + b * 2u, bp + 0u, 8u);
                        } else if (is_q5_0) {
                            const uint16_t d16 = static_cast<uint16_t>(bp[0]) |
                                                 (static_cast<uint16_t>(bp[1]) << 8);
                            uint32_t qh = 0u;
                            std::memcpy(&qh, bp + 2u, 4u);
                            row_s[b] = qh;
                            if ((b & 1u) == 0u) {
                                row_s[n_blk + (b >> 1u)] = static_cast<uint32_t>(d16);
                            } else {
                                row_s[n_blk + (b >> 1u)] |= (static_cast<uint32_t>(d16) << 16);
                            }
                        } else {
                            const uint16_t d16 = static_cast<uint16_t>(bp[d_off]) |
                                                 (static_cast<uint16_t>(bp[d_off + 1u]) << 8);
                            if ((b & 1u) == 0u) {
                                row_s[b >> 1u] = static_cast<uint32_t>(d16);
                            } else {
                                row_s[b >> 1u] |= (static_cast<uint32_t>(d16) << 16);
                            }
                        }
                    }
                }
                out_qs = hal.create_buffer(align_up_16(std::max<size_t>(16u, qs_sz)), wgpu_hal::BUF_DEFAULT, td.name.c_str());
                out_sc = hal.create_buffer(align_up_16(std::max<size_t>(16u, sc_sz)), wgpu_hal::BUF_DEFAULT,
                                           (is_q5_0 || is_q3_k || is_iq4_xs) ? "llmoo_q_meta" : "llmoo_q_sc");
                return out_qs.valid() && out_sc.valid() &&
                       (qs_sz == 0 || hal.write_buffer(out_qs, qs_buf_host.data(), qs_sz, 0)) &&
                       (sc_sz == 0 || hal.write_buffer(out_sc, sc_buf_host.data(), sc_sz, 0));
            };

            if (rps < N) {
                for (size_t r0 = 0; r0 < N; r0 += rps) {
                    const size_t rc = std::min(rps, N - r0);
                    GpuWeightShard sh;
                    sh.row_start = static_cast<int>(r0);
                    sh.rows      = static_cast<int>(rc);
                    sh.qs_bytes  = rc * row_qs_bytes;
                    if (!upload_split_slice(r0, rc, sh.buf, sh.scales_buf)) {
                        cleanup_partial();
                        return false;
                    }
                    gw.shards.push_back(sh);
                }
            } else {
                if (!upload_split_slice(0, N, gw.buf, gw.scales_buf)) {
                    cleanup_partial();
                    return false;
                }
            }

            gw.dtype          = td.dtype;
            gw.raw_bytes      = expected_bytes;
            gw.qs_bytes       = N * row_qs_bytes;
            gw.row_scale_u32  = row_sc;
            gw.is_split_quant = true;
            out_weight_shapes[td.name] = TensorShape{td.dims, gw.dtype, gw.raw_bytes};
            weight_order.push_back(td.name);
            weights[td.name] = std::move(gw);
            return true;
        }

        // Path C: Other 2D native dtypes (F32, F16, BF16, Q4_K, Q5_K)
        const bool keep_native_2d = (td.dims.size() == 2) && (raw_ptr != nullptr) && !td.fp8_quant.enabled &&
                                    (td.dtype == DType::F32 || td.dtype == DType::F16 ||
                                     td.dtype == DType::BF16 ||
                                     (td.dtype == DType::Q4_K && (K % 256u) == 0u) ||
                                     (td.dtype == DType::Q5_K && (K % 256u) == 0u));
        if (keep_native_2d) {
            gw.dtype     = td.dtype;
            gw.raw_bytes = expected_bytes;
            gw.qs_bytes  = expected_bytes;
            const size_t row_bytes = (N > 0) ? (expected_bytes / N) : expected_bytes;
            if (!upload_contiguous_2d(raw_ptr, expected_bytes, row_bytes)) {
                return false;
            }
        } else {
            // Path D: 1D/3D/4D or exotic quant -> decode to F32 on host
            std::vector<float> f32_tmp;
            std::string dec_err;
            if (!io::decode_tensor_f32(td, f32_tmp, &dec_err)) {
                if (!raw_ptr || !dequantize_host_to_f32(td.dtype, raw_ptr, gw.numel, f32_tmp)) {
                    return false;
                }
            }
            gw.dtype     = DType::F32;
            gw.raw_bytes = gw.numel * sizeof(float);
            gw.qs_bytes  = gw.raw_bytes;
            if (!upload_contiguous_2d(reinterpret_cast<const uint8_t*>(f32_tmp.data()),
                                      gw.raw_bytes, K * sizeof(float))) {
                return false;
            }
        }

        out_weight_shapes[td.name] = TensorShape{td.dims, gw.dtype, gw.raw_bytes};
        weight_order.push_back(td.name);
        weights[td.name] = std::move(gw);
        return true;
    }

    // ========================================================================
    // Universal Op Dispatch (ALL 37 LLMOO_OP_LIST entries)
    // ========================================================================
    void op_EMBEDDING(const OpNode& node, ExecCtx& c) {
        if (!c.tokens_buf.valid() || c.n_tokens <= 0) return;
        const GpuWeight* w = find_weight(node.weight);
        if (!w) return;
        const uint32_t L = static_cast<uint32_t>(c.n_tokens);
        const uint32_t D = static_cast<uint32_t>(w->cols);
        const uint32_t V = static_cast<uint32_t>(w->rows);
        GpuTensor out = alloc_tensor(w->cols, c.n_tokens);

        auto dispatch_emb = [&](BufferHandle w_buf, BufferHandle w_sc, BufferHandle w_bi,
                                uint32_t row_start, uint32_t row_count) {
            if (w->is_mlx_affine) {
                const uint32_t extra0 = static_cast<uint32_t>(w->mlx_group_size);
                const uint32_t extra1 = (w->row_scale_u32 << 2u) |
                                        ((w->mlx_bits == 4 ? 1u : 0u) << 1u) |
                                        (w->mlx_scale_is_bf16 ? 1u : 0u);
                EmbQuantParams p{L, D, V, extra0, extra1, row_start, row_count, 0u};
                hal.dispatch(pipe("emb_mlx_affine", wgpu_shaders::kEmbeddingMlxAffine),
                             {w_buf, w_sc, w_bi, c.tokens_buf, out.buf},
                             &p, sizeof(p), div_ceil_u32(D, 256u), L, 1u);
                return;
            }
            if (w->is_split_quant) {
                EmbQuantParams p{L, D, V, w->row_scale_u32, 0u, row_start, row_count, 0u};
                PipelineHandle ph{};
                if (w->dtype == DType::Q8_0)        ph = pipe("emb_q8_0_split",   wgpu_shaders::kEmbeddingQ8_0Split);
                else if (w->dtype == DType::Q4_0)   ph = pipe("emb_q4_0_split",   wgpu_shaders::kEmbeddingQ4_0Split);
                else if (w->dtype == DType::Q5_0)   ph = pipe("emb_q5_0_split",   wgpu_shaders::kEmbeddingQ5_0Split);
                else if (w->dtype == DType::Q2_K)   ph = pipe("emb_q2_k_split",   wgpu_shaders::kEmbeddingQ2_KSplit);
                else if (w->dtype == DType::Q3_K)   ph = pipe("emb_q3_k_split",   wgpu_shaders::kEmbeddingQ3_KSplit);
                else if (w->dtype == DType::IQ4_NL) ph = pipe("emb_iq4_nl_split", wgpu_shaders::kEmbeddingIQ4_NLSplit);
                else if (w->dtype == DType::IQ4_XS) ph = pipe("emb_iq4_xs_split", wgpu_shaders::kEmbeddingIQ4_XSSplit);
                else                                ph = pipe("emb_q6_k_split",   wgpu_shaders::kEmbeddingQ6_KSplit);
                hal.dispatch(ph, {w_buf, w_sc, c.tokens_buf, out.buf},
                             &p, sizeof(p), div_ceil_u32(D, 256u), L, 1u);
                return;
            }
            EmbQuantParams p{L, D, V, 0u, 0u, row_start, row_count, 0u};
            PipelineHandle ph{};
            switch (w->dtype) {
                case DType::F32:  ph = pipe("emb_f32",  wgpu_shaders::kEmbeddingF32);  break;
                case DType::F16:  ph = pipe("emb_f16",  wgpu_shaders::kEmbeddingF16);  break;
                case DType::BF16: ph = pipe("emb_bf16", wgpu_shaders::kEmbeddingBF16); break;
                case DType::Q8_0: ph = pipe("emb_q8_0", wgpu_shaders::kEmbeddingQ8_0); break;
                case DType::Q4_0: ph = pipe("emb_q4_0", wgpu_shaders::kEmbeddingQ4_0); break;
                case DType::Q4_K: ph = pipe("emb_q4_k", wgpu_shaders::kEmbeddingQ4_K); break;
                case DType::Q5_K: ph = pipe("emb_q5_k", wgpu_shaders::kEmbeddingQ5_K); break;
                case DType::Q6_K: ph = pipe("emb_q6_k", wgpu_shaders::kEmbeddingQ6_K); break;
                default:          ph = pipe("emb_f32",  wgpu_shaders::kEmbeddingF32);  break;
            }
            hal.dispatch(ph, {w_buf, c.tokens_buf, out.buf}, &p, sizeof(p), div_ceil_u32(D, 256u), L, 1u);
        };

        if (w->shards.empty()) {
            dispatch_emb(w->buf, w->scales_buf, w->biases_buf, 0u, 0u);
        } else {
            for (const auto& sh : w->shards) {
                dispatch_emb(sh.buf, sh.scales_buf, sh.biases_buf,
                             static_cast<uint32_t>(sh.row_start), static_cast<uint32_t>(sh.rows));
            }
        }
        c.slots[node.out] = out;
    }

    void op_RMS_NORM(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const GpuWeight* w = node.weight.empty() ? nullptr : find_weight(node.weight);
        const float eps    = (node.attr.eps > 0.0f) ? node.attr.eps : cfg.get_float("rms_eps", 1e-6f);
        const int norm_d   = w ? w->cols : ((node.attr.head_dim > 0) ? node.attr.head_dim : x.cols);
        const int n_grp    = (norm_d > 0 && (x.cols % norm_d) == 0) ? (x.cols / norm_d) : 1;
        const int g_dim    = x.cols / n_grp;
        GpuTensor y        = alloc_tensor(x.cols, x.rows);
        RmsNormParams p{
            static_cast<uint32_t>(x.rows),
            static_cast<uint32_t>(x.cols),
            static_cast<uint32_t>(g_dim),
            w ? 1u : 0u,
            node.attr.add_one_weight ? 1u : 0u,
            eps, 0u, 0u
        };
        BufferHandle wbuf = w ? w->buf : hal.dummy_buffer();
        hal.dispatch(pipe("rms_norm", wgpu_shaders::kRmsNorm), {x.buf, wbuf, y.buf}, &p, sizeof(p),
                     static_cast<uint32_t>(n_grp), static_cast<uint32_t>(x.rows), 1u);
        c.slots[node.out] = y;
    }

    void op_LINEAR(const OpNode& node, ExecCtx& c) {
        const auto& x      = c.slots.at(node.in0);
        const GpuWeight* w = find_weight(node.weight);
        if (!w) return;
        const GpuWeight* b = (!node.bias.empty()) ? find_weight(node.bias) : nullptr;
        GpuTensor y        = alloc_tensor(w->rows, x.rows);
        const uint32_t M   = static_cast<uint32_t>(x.rows);
        const uint32_t N   = static_cast<uint32_t>(w->rows);
        const uint32_t K   = static_cast<uint32_t>(w->cols);
        dispatch_linear_ex(*w, x.buf, b ? b->buf : BufferHandle{}, BufferHandle{}, y.buf, M, N, K, b != nullptr, false);
        c.slots[node.out] = y;
    }

    void op_ROPE_NEOX(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const OpShapeInfo* sh = (c.compiled && c.op_idx < c.compiled->op_shapes.size())
                                    ? &c.compiled->op_shapes[c.op_idx] : nullptr;
        const int hd = (sh && sh->head_dim > 0) ? sh->head_dim
                     : ((node.attr.head_dim > 0) ? node.attr.head_dim : cfg.get_int("head_dim", 64));
        const int nh = x.cols / std::max(1, hd);
        const int rope_dims = std::max(2, static_cast<int>(std::lround(static_cast<float>(hd) * node.attr.rope_rotary)));
        const float rbase   = (sh && sh->rope_base > 0.0f) ? sh->rope_base : cfg.get_float("rope_base", 10000.0f);
        const float fscale  = cfg.get_float("rope_freq_scale", 1.0f);
        const GpuWeight* freqs = node.weight.empty() ? nullptr : find_weight(node.weight);

        GpuTensor y = alloc_tensor(x.cols, x.rows);
        const uint32_t total_pairs = static_cast<uint32_t>(x.rows * nh * (hd / 2));
        BufferHandle fbuf = freqs ? freqs->buf : hal.dummy_buffer();

        if (node.attr.rope_2d && rope_dims >= 4) {
            int H = node.attr.in_h;
            int W = node.attr.in_w;
            if (H <= 0 && W <= 0) {
                H = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(x.rows)))));
                W = std::max(1, x.rows / H);
            } else if (H <= 0) {
                H = std::max(1, x.rows / W);
            } else if (W <= 0) {
                W = std::max(1, x.rows / H);
            }
            Rope2DParams p{
                static_cast<uint32_t>(x.rows),
                static_cast<uint32_t>(nh),
                static_cast<uint32_t>(hd),
                static_cast<uint32_t>(rope_dims),
                static_cast<uint32_t>(H),
                static_cast<uint32_t>(W),
                node.attr.rope_interleaved ? 1u : 0u,
                freqs ? 1u : 0u,
                freqs ? static_cast<uint32_t>(freqs->numel) : 0u,
                rbase,
                0u, 0u
            };
            hal.dispatch(pipe("rope_2d", wgpu_shaders::kRope2D), {x.buf, fbuf, y.buf}, &p, sizeof(p), grid_1d_256(total_pairs));
            c.slots[node.out] = y;
            return;
        }

        if (c.ragged_env && c.pos_ids_buf.valid()) {
            RopeRaggedParams rp{
                static_cast<uint32_t>(x.rows),
                static_cast<uint32_t>(nh),
                static_cast<uint32_t>(hd),
                static_cast<uint32_t>(rope_dims),
                node.attr.rope_interleaved ? 1u : 0u,
                freqs ? 1u : 0u,
                freqs ? static_cast<uint32_t>(freqs->numel) : 0u,
                0u,
                rbase,
                fscale,
                0u, 0u
            };
            hal.dispatch(pipe("rope_ragged", wgpu_shaders::kRopeRagged),
                         {x.buf, fbuf, c.pos_ids_buf, y.buf}, &rp, sizeof(rp), grid_1d_256(total_pairs));
            c.slots[node.out] = y;
            return;
        }

        RopeParams p{
            static_cast<uint32_t>(x.rows),
            static_cast<uint32_t>(nh),
            static_cast<uint32_t>(hd),
            static_cast<uint32_t>(rope_dims),
            static_cast<uint32_t>(std::max(0, c.n_past)),
            node.attr.rope_interleaved ? 1u : 0u,
            freqs ? 1u : 0u,
            freqs ? static_cast<uint32_t>(freqs->numel) : 0u,
            rbase,
            fscale,
            0u, 0u
        };
        hal.dispatch(pipe("rope", wgpu_shaders::kRope), {x.buf, fbuf, y.buf}, &p, sizeof(p), grid_1d_256(total_pairs));
        c.slots[node.out] = y;
    }

    void op_CACHE_APPEND(const OpNode& node, ExecCtx& c) {
        const auto& src = c.slots.at(node.in0);
        if (c.is_training) {
            c.slots[node.out] = src;
            return;
        }
        if (c.ragged_env && c.paged_state) {
            auto bit = c.paged_state->paged_banks.find(node.weight);
            if (bit == c.paged_state->paged_banks.end()) return;
            auto& wb = bit->second;
            const int l = std::clamp(node.layer_idx, 0, static_cast<int>(wb.layers.size()) - 1);
            PagedKvScatterParams sp{
                static_cast<uint32_t>(src.rows),
                static_cast<uint32_t>(wb.feature_dim),
                static_cast<uint32_t>(wb.page_size),
                static_cast<uint32_t>(c.max_pages_per_seq)
            };
            hal.dispatch(pipe("paged_kv_scatter", wgpu_shaders::kPagedKvScatter),
                         {src.buf, c.pos_ids_buf, c.seq_ids_buf, c.page_table_buf, wb.layers[static_cast<size_t>(l)]},
                         &sp, sizeof(sp), grid_1d_256(static_cast<uint32_t>(src.rows * wb.feature_dim)));
            c.paged_refs[node.out] = PagedCacheRef{node.weight, l, 0, wb.layers[static_cast<size_t>(l)]};
            c.slots[node.out]      = src;
            return;
        }
        auto& bank = caches.at(node.weight);
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? std::max(0, node.layer_idx) : 0);
        const uint32_t D = static_cast<uint32_t>(bank.spec.feature_dim);
        const uint32_t L = static_cast<uint32_t>(src.rows);
        CacheParams p{L, D, static_cast<uint32_t>(std::max(0, c.n_past)),
                      static_cast<uint32_t>(bank.spec.length), 0u, 0u, 0u, 0u};
        if (bank.is_f16) {
            hal.dispatch(pipe("cache_write_f16", wgpu_shaders::kCacheWriteF16), {src.buf, bank.layers[l]},
                         &p, sizeof(p), grid_1d_256(L * (D >> 1u)));
        } else {
            hal.dispatch(pipe("cache_write", wgpu_shaders::kCacheWrite), {src.buf, bank.layers[l]},
                         &p, sizeof(p), grid_1d_256(L * D));
        }
        const int total_len = std::min(bank.spec.length, c.n_past + src.rows);
        bank.filled[l] = total_len;
        c.slots[node.out] = GpuTensor{bank.spec.feature_dim, total_len, bank.layers[l], true, 0, bank.is_f16};
    }

    void op_CACHE_RING(const OpNode& node, ExecCtx& c) {
        const auto& src = c.slots.at(node.in0);
        if (c.is_training) {
            c.slots[node.out] = src;
            return;
        }
        if (c.ragged_env && c.paged_state) {
            auto bit = c.paged_state->paged_banks.find(node.weight);
            if (bit == c.paged_state->paged_banks.end()) return;
            auto& wb = bit->second;
            const int l = std::clamp(node.layer_idx, 0, static_cast<int>(wb.layers.size()) - 1);
            PagedKvScatterParams sp{
                static_cast<uint32_t>(src.rows),
                static_cast<uint32_t>(wb.feature_dim),
                static_cast<uint32_t>(wb.page_size),
                static_cast<uint32_t>(c.max_pages_per_seq)
            };
            hal.dispatch(pipe("paged_kv_scatter", wgpu_shaders::kPagedKvScatter),
                         {src.buf, c.pos_ids_buf, c.seq_ids_buf, c.page_table_buf, wb.layers[static_cast<size_t>(l)]},
                         &sp, sizeof(sp), grid_1d_256(static_cast<uint32_t>(src.rows * wb.feature_dim)));
            const int win = (wb.window > 0) ? wb.window : node.attr.ring_len;
            c.paged_refs[node.out] = PagedCacheRef{node.weight, l, win, wb.layers[static_cast<size_t>(l)]};
            c.slots[node.out]      = src;
            return;
        }
        auto& bank = caches.at(node.weight);
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? std::max(0, node.layer_idx) : 0);
        const int rlen = (node.attr.ring_len > 0) ? node.attr.ring_len : bank.spec.length;
        const uint32_t D = static_cast<uint32_t>(bank.spec.feature_dim);
        const uint32_t L = static_cast<uint32_t>(src.rows);
        CacheParams p{L, D, static_cast<uint32_t>(std::max(0, c.n_past)),
                      static_cast<uint32_t>(bank.spec.length), 1u, static_cast<uint32_t>(rlen), 0u, 0u};
        if (bank.is_f16) {
            hal.dispatch(pipe("cache_write_f16", wgpu_shaders::kCacheWriteF16), {src.buf, bank.layers[l]},
                         &p, sizeof(p), grid_1d_256(L * (D >> 1u)));
        } else {
            hal.dispatch(pipe("cache_write", wgpu_shaders::kCacheWrite), {src.buf, bank.layers[l]},
                         &p, sizeof(p), grid_1d_256(L * D));
        }
        const int total_len = c.n_past + src.rows;
        bank.filled[l] = std::min(rlen, total_len);
        c.slots[node.out] = GpuTensor{bank.spec.feature_dim, total_len, bank.layers[l], true, rlen, bank.is_f16};
    }

    void op_CACHE_SET(const OpNode& node, ExecCtx& c) {
        const auto& src = c.slots.at(node.in0);
        if (c.is_training) {
            c.slots[node.out] = src;
            return;
        }
        if (c.ragged_env && c.paged_state) {
            auto sit = c.paged_state->slot_banks.find(node.weight);
            if (sit != c.paged_state->slot_banks.end()) {
                auto& sb = sit->second;
                const int l = std::clamp(node.layer_idx, 0, static_cast<int>(sb.layers.size()) - 1);
                const uint32_t B = static_cast<uint32_t>(c.ragged_env->cu_seqlens.size() - 1);
                SlotStateWriteParams sp{
                    B,
                    static_cast<uint32_t>(sb.state_len),
                    static_cast<uint32_t>(sb.feature_dim),
                    0u
                };
                hal.dispatch(pipe("slot_state_write", wgpu_shaders::kSlotStateWrite),
                             {src.buf, c.cu_seqlens_buf, c.state_slots_buf, sb.layers[static_cast<size_t>(l)]},
                             &sp, sizeof(sp), grid_1d_256(B * sp.state_len * sp.D));
            }
            c.slots[node.out] = src;
            return;
        }
        auto& bank = caches.at(node.weight);
        const size_t l = static_cast<size_t>(bank.spec.per_layer ? std::max(0, node.layer_idx) : 0);
        const int D = bank.spec.feature_dim;
        const int rows = std::min(src.rows, bank.spec.length);
        const int src_start = std::max(0, src.rows - rows);
        const size_t copy_bytes = static_cast<size_t>(rows) * static_cast<size_t>(D) * sizeof(float);
        const size_t src_off    = static_cast<size_t>(src_start) * static_cast<size_t>(D) * sizeof(float);
        hal.copy_buffer(src.buf, src_off, bank.layers[l], 0, copy_bytes);
        bank.filled[l] = rows;
        c.slots[node.out] = src;
    }

    void dispatch_attention_kernel(const GpuTensor& q,
                                   const GpuTensor& k,
                                   const GpuTensor& v,
                                   const GpuTensor& out,
                                   const AttnParams& p,
                                   int nh,
                                   int hd) {
        if (k.is_f16 && v.is_f16 && hd > 0 && hd <= 256 && (hd & 3) == 0) {
            hal.dispatch(pipe("attention_fast_f16", wgpu_shaders::kAttentionFastF16),
                         {q.buf, k.buf, v.buf, out.buf}, &p, sizeof(p),
                         static_cast<uint32_t>(nh), static_cast<uint32_t>(q.rows), 1u);
        } else if (!k.is_f16 && !v.is_f16 && hd > 0 && hd <= 256 && (hd & 3) == 0) {
            hal.dispatch(pipe("attention_fast_f32", wgpu_shaders::kAttentionFastF32),
                         {q.buf, k.buf, v.buf, out.buf}, &p, sizeof(p),
                         static_cast<uint32_t>(nh), static_cast<uint32_t>(q.rows), 1u);
        } else {
            hal.dispatch(pipe("attention", wgpu_shaders::kAttention),
                         {q.buf, k.buf, v.buf, out.buf}, &p, sizeof(p),
                         static_cast<uint32_t>(nh), static_cast<uint32_t>(q.rows), 1u);
        }
    }

    void op_GQA_ATTENTION(const OpNode& node, ExecCtx& c) {
        const auto& q = c.slots.at(node.in0);
        const OpShapeInfo* sh = (c.compiled && c.op_idx < c.compiled->op_shapes.size())
                                    ? &c.compiled->op_shapes[c.op_idx] : nullptr;
        const int nh   = (sh && sh->n_head > 0) ? sh->n_head : std::max(1, cfg.get_int("n_head", 1));
        const int nkv  = (sh && sh->n_head_kv > 0) ? sh->n_head_kv : std::max(1, cfg.get_int("n_head_kv", 1));
        const int hd   = (sh && sh->head_dim > 0) ? sh->head_dim : (q.cols / nh);
        const float sc = (sh && sh->scale > 0.0f) ? sh->scale : (1.0f / std::sqrt(static_cast<float>(hd)));
        const float cap = (sh && sh->softcap > 0.0f) ? sh->softcap : node.attr.softcap;

        if (c.ragged_env && c.paged_state &&
            c.paged_refs.count(node.in1) && c.paged_refs.count(node.in2)) {
            const auto& kref = c.paged_refs.at(node.in1);
            const auto& vref = c.paged_refs.at(node.in2);
            const auto& kwb  = c.paged_state->paged_banks.at(kref.cache_name);
            const int win    = (kref.window > 0) ? kref.window
                             : ((node.attr.ring_len > 0) ? node.attr.ring_len
                                                         : ((sh && sh->ring_len > 0) ? sh->ring_len : 0));
            const int max_steps = (win > 0) ? std::min(c.max_k_steps, win) : c.max_k_steps;
            GpuTensor out = alloc_tensor(nh * hd, q.rows);
            VarlenPagedAttnParams ap{
                static_cast<uint32_t>(q.rows),
                static_cast<uint32_t>(nh),
                static_cast<uint32_t>(nkv),
                static_cast<uint32_t>(hd),
                static_cast<uint32_t>(kwb.page_size),
                static_cast<uint32_t>(c.max_pages_per_seq),
                static_cast<uint32_t>(std::max(0, win)),
                static_cast<uint32_t>(std::max(1, max_steps)),
                sc, cap, 0u, 0u
            };
            hal.dispatch(pipe("varlen_paged_gqa_attention", wgpu_shaders::kVarlenPagedGqaAttention),
                         {q.buf, kref.buf, vref.buf, c.pos_ids_buf, c.seq_ids_buf, c.page_table_buf, out.buf},
                         &ap, sizeof(ap), static_cast<uint32_t>(nh), static_cast<uint32_t>(q.rows), 1u);
            c.slots[node.out] = out;
            return;
        }

        const auto& k = c.slots.at(node.in1);
        const auto& v = c.slots.at(node.in2);
        const int rlen = (node.attr.ring_len > 0) ? node.attr.ring_len
                       : ((sh && sh->ring_len > 0) ? sh->ring_len : k.ring_len);

        GpuTensor out = alloc_tensor(nh * hd, q.rows);
        AttnParams p{
            static_cast<uint32_t>(q.rows),
            static_cast<uint32_t>(k.rows),
            static_cast<uint32_t>(nh),
            static_cast<uint32_t>(nkv),
            static_cast<uint32_t>(hd),
            static_cast<uint32_t>(std::max(0, c.n_past)),
            static_cast<uint32_t>(std::max(0, rlen)),
            0u,
            sc, cap, 0u, 0u
        };
        dispatch_attention_kernel(q, k, v, out, p, nh, hd);
        c.slots[node.out] = out;
    }

    void op_BIDIR_ATTENTION(const OpNode& node, ExecCtx& c) {
        const auto& q = c.slots.at(node.in0);
        const auto& k = c.slots.at(node.in1);
        const auto& v = c.slots.at(node.in2);
        const int nh   = (node.attr.n_head > 0) ? node.attr.n_head : std::max(1, cfg.get_int("n_head", 1));
        const int hd   = (node.attr.head_dim > 0) ? node.attr.head_dim : (q.cols / nh);
        const int nkv  = (node.attr.n_head_kv > 0) ? node.attr.n_head_kv : std::max(1, k.cols / std::max(1, hd));
        const float sc = (node.attr.scale > 0.0f) ? node.attr.scale : (1.0f / std::sqrt(static_cast<float>(hd)));

        GpuTensor out = alloc_tensor(nh * hd, q.rows);
        AttnParams p{
            static_cast<uint32_t>(q.rows),
            static_cast<uint32_t>(k.rows),
            static_cast<uint32_t>(nh),
            static_cast<uint32_t>(nkv),
            static_cast<uint32_t>(hd),
            0u, 0u, 1u,
            sc, node.attr.softcap, 0u, 0u
        };
        dispatch_attention_kernel(q, k, v, out, p, nh, hd);
        c.slots[node.out] = out;
    }

    void op_CROSS_ATTENTION(const OpNode& node, ExecCtx& c) {
        const auto& q = c.slots.at(node.in0);
        const auto& k = c.slots.at(node.in1);
        const auto& v = c.slots.at(node.in2);
        const int nh   = (node.attr.n_head > 0) ? node.attr.n_head : std::max(1, cfg.get_int("n_head", 1));
        const int hd   = (node.attr.head_dim > 0) ? node.attr.head_dim : std::max(1, q.cols / nh);
        const int nkv  = (node.attr.n_head_kv > 0) ? node.attr.n_head_kv : std::max(1, k.cols / hd);
        const float sc = (node.attr.scale > 0.0f) ? node.attr.scale : (1.0f / std::sqrt(static_cast<float>(hd)));

        GpuTensor out = alloc_tensor(nh * hd, q.rows);
        AttnParams p{
            static_cast<uint32_t>(q.rows),
            static_cast<uint32_t>(k.rows),
            static_cast<uint32_t>(nh),
            static_cast<uint32_t>(nkv),
            static_cast<uint32_t>(hd),
            0u, 0u, 2u,
            sc, node.attr.softcap, 0u, 0u
        };
        dispatch_attention_kernel(q, k, v, out, p, nh, hd);
        c.slots[node.out] = out;
    }

    void op_SWIGLU(const OpNode& node, ExecCtx& c) {
        const auto& g = c.slots.at(node.in0);
        const auto& u = c.slots.at(node.in1);
        GpuTensor y   = alloc_tensor(g.cols, g.rows);
        dispatch_binary_2d(g.buf, static_cast<uint32_t>(g.rows), static_cast<uint32_t>(g.cols),
                           u.buf, static_cast<uint32_t>(u.rows), static_cast<uint32_t>(u.cols),
                           y.buf, static_cast<uint32_t>(g.rows), static_cast<uint32_t>(g.cols), 4u);
        c.slots[node.out] = y;
    }

    void op_GEGLU(const OpNode& node, ExecCtx& c) {
        const auto& g = c.slots.at(node.in0);
        const auto& u = c.slots.at(node.in1);
        GpuTensor y   = alloc_tensor(g.cols, g.rows);
        dispatch_binary_2d(g.buf, static_cast<uint32_t>(g.rows), static_cast<uint32_t>(g.cols),
                           u.buf, static_cast<uint32_t>(u.rows), static_cast<uint32_t>(u.cols),
                           y.buf, static_cast<uint32_t>(g.rows), static_cast<uint32_t>(g.cols), 5u);
        c.slots[node.out] = y;
    }

    void op_LAYER_NORM(const OpNode& node, ExecCtx& c) {
        const auto& x      = c.slots.at(node.in0);
        const GpuWeight* w = node.weight.empty() ? nullptr : find_weight(node.weight);
        const GpuWeight* b = node.bias.empty() ? nullptr : find_weight(node.bias);
        const float eps    = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
        GpuTensor y        = alloc_tensor(x.cols, x.rows);
        LayerNormParams p{
            static_cast<uint32_t>(x.rows),
            static_cast<uint32_t>(x.cols),
            w ? 1u : 0u,
            b ? 1u : 0u,
            eps, 0u, 0u, 0u
        };
        hal.dispatch(pipe("layer_norm", wgpu_shaders::kLayerNorm),
                     {x.buf, w ? w->buf : hal.dummy_buffer(), b ? b->buf : hal.dummy_buffer(), y.buf},
                     &p, sizeof(p), static_cast<uint32_t>(x.rows), 1u, 1u);
        c.slots[node.out] = y;
    }

    void op_SLICE_QKV(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const int d   = x.cols / 3;
        GpuTensor q   = alloc_tensor(d, x.rows);
        GpuTensor k   = alloc_tensor(d, x.rows);
        GpuTensor v   = alloc_tensor(d, x.rows);
        const uint32_t hd = (node.attr.head_dim > 0 && (d % node.attr.head_dim) == 0)
                                ? static_cast<uint32_t>(node.attr.head_dim)
                                : 0u;
        SliceQkvParams p{static_cast<uint32_t>(x.rows), static_cast<uint32_t>(d), hd, 0u};
        hal.dispatch(pipe("slice_qkv", wgpu_shaders::kSliceQkv), {x.buf, q.buf, k.buf, v.buf},
                     &p, sizeof(p), grid_1d_256(static_cast<uint32_t>(x.rows * d)));
        c.slots[node.out] = q;
        if (node.extra_outs.size() >= 2) {
            c.slots[node.extra_outs[0]] = k;
            c.slots[node.extra_outs[1]] = v;
        }
    }

    void op_SPATIAL_MERGE(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor out = alloc_tensor(x.cols * 4, std::max(1, x.rows / 4));
        hal.copy_buffer(x.buf, 0, out.buf, 0, x.numel() * sizeof(float));
        c.slots[node.out] = out;
    }

    void op_LOGIT_SOFTCAP(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        const float cap = (node.attr.softcap > 0.0f) ? node.attr.softcap : 30.0f;
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 12u, cap);
        c.slots[node.out] = y;
    }

    void op_RELU(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 0u);
        c.slots[node.out] = y;
    }

    void op_GELU(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), node.attr.gelu_tanh ? 1u : 20u);
        c.slots[node.out] = y;
    }

    void op_SILU(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 2u);
        c.slots[node.out] = y;
    }

    void op_SIGMOID(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 3u);
        c.slots[node.out] = y;
    }

    void run_binary_broadcast(const OpNode& node, ExecCtx& c, uint32_t op_code) {
        const auto& a = c.slots.at(node.in0);
        BufferHandle bbuf{};
        int b_rows = 1, b_cols = 1;
        if (!node.in1.empty()) {
            const auto& b = c.slots.at(node.in1);
            bbuf   = b.buf;
            b_rows = b.rows;
            b_cols = b.cols;
        } else if (!node.weight.empty()) {
            const GpuWeight* w = find_weight(node.weight);
            if (!w) return;
            bbuf   = w->buf;
            b_rows = 1;
            b_cols = static_cast<int>(w->numel);
        } else {
            return;
        }
        const int out_r = std::max(a.rows, b_rows);
        const int out_c = std::max(a.cols, b_cols);
        GpuTensor y     = alloc_tensor(out_c, out_r);
        dispatch_binary_2d(a.buf, static_cast<uint32_t>(a.rows), static_cast<uint32_t>(a.cols),
                           bbuf,  static_cast<uint32_t>(b_rows), static_cast<uint32_t>(b_cols),
                           y.buf, static_cast<uint32_t>(out_r),  static_cast<uint32_t>(out_c),
                           op_code);
        c.slots[node.out] = y;
    }

    void op_EW_MUL(const OpNode& node, ExecCtx& c)    { run_binary_broadcast(node, c, 2u); }
    void op_EW_ADD(const OpNode& node, ExecCtx& c)    { run_binary_broadcast(node, c, 0u); }
    void op_EW_SUB(const OpNode& node, ExecCtx& c)    { run_binary_broadcast(node, c, 1u); }
    void op_EW_DIV(const OpNode& node, ExecCtx& c)    { run_binary_broadcast(node, c, 3u); }
    void op_EW_MINMAX(const OpNode& node, ExecCtx& c) { run_binary_broadcast(node, c, node.attr.is_min ? 7u : 6u); }

    void op_SCALE(const OpNode& node, ExecCtx& c) {
        const GpuWeight* w = node.weight.empty() ? nullptr : find_weight(node.weight);
        if (node.in0.empty() || !c.slots.count(node.in0)) {
            if (!w) return;
            const int C = (node.attr.reshape_dim > 0) ? node.attr.reshape_dim : std::max(1, w->cols);
            const int R = std::max(1, static_cast<int>(w->numel) / C);
            GpuTensor y = alloc_tensor(C, R);
            if (node.attr.scale != 0.0f && node.attr.scale != 1.0f) {
                dispatch_unary(w->buf, y.buf, static_cast<uint32_t>(R * C), 11u, node.attr.scale);
            } else {
                hal.copy_buffer(w->buf, 0, y.buf, 0, static_cast<size_t>(R) * static_cast<size_t>(C) * sizeof(float));
            }
            c.slots[node.out] = y;
            return;
        }
        const auto& x      = c.slots.at(node.in0);
        GpuTensor y        = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 11u,
                       node.attr.scale, w ? w->buf : BufferHandle{});
        c.slots[node.out] = y;
    }

    void op_SLICE(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        if (node.attr.axis == 0 || node.attr.axis == -2) {
            int off = node.attr.slice_offset;
            int len = node.attr.slice_len;
            if (!node.in1.empty() && c.slots.count(node.in1)) {
                const auto& r = c.slots.at(node.in1);
                const size_t rn = std::min<size_t>(2u, r.numel());
                std::vector<float> rv(rn, 0.0f);
                if (rn > 0 && hal.read_buffer(r.buf, rv.data(), rn * sizeof(float), 0)) {
                    off = static_cast<int>(std::lround(rv[0]));
                    if (rn >= 2) len = static_cast<int>(std::lround(rv[1]));
                }
            }
            if (off < 0) off += x.rows;
            off = std::clamp(off, 0, x.rows);
            if (len <= 0) len = x.rows - off;
            len = std::clamp(len, 0, x.rows - off);
            GpuTensor y = alloc_tensor(x.cols, std::max(1, len));
            if (len > 0) {
                const size_t byte_off = static_cast<size_t>(off) * static_cast<size_t>(x.cols) * sizeof(float);
                const size_t byte_len = static_cast<size_t>(len) * static_cast<size_t>(x.cols) * sizeof(float);
                hal.copy_buffer(x.buf, byte_off, y.buf, 0, byte_len);
            }
            c.slots[node.out] = y;
            return;
        }
        const int off = node.attr.slice_offset;
        const int len = node.attr.slice_len;
        GpuTensor y   = alloc_tensor(len, x.rows);
        SliceParams p{
            static_cast<uint32_t>(x.rows),
            static_cast<uint32_t>(x.cols),
            static_cast<uint32_t>(off),
            static_cast<uint32_t>(len)
        };
        hal.dispatch(pipe("slice_feat", wgpu_shaders::kSliceFeat), {x.buf, y.buf},
                     &p, sizeof(p), grid_1d_256(static_cast<uint32_t>(x.rows * len)));
        c.slots[node.out] = y;
    }

    void op_CONV1D(const OpNode& node, ExecCtx& c) {
        const auto& x      = c.slots.at(node.in0);
        const GpuWeight* w = find_weight(node.weight);
        if (!w) return;
        const GpuWeight* b = node.bias.empty() ? nullptr : find_weight(node.bias);

        int w_cin  = x.cols;
        int K      = 1;
        int cout_c = w->rows;
        if (w->dims.size() == 3) {
            w_cin  = static_cast<int>(w->dims[0]);
            K      = static_cast<int>(w->dims[1]);
            cout_c = static_cast<int>(w->dims[2]);
        } else if (w->cols > 0 && w_cin > 0 && (w->cols % w_cin) == 0) {
            K = w->cols / w_cin;
        }
        const int stride = std::max(1, node.attr.stride);
        const int pad    = std::max(0, node.attr.padding);
        const int dil    = std::max(1, node.attr.dilation);
        const int groups = std::max(1, node.attr.groups);
        const int eff_k  = (K - 1) * dil + 1;
        const int l_out  = std::max(1, (x.rows + 2 * pad - eff_k) / stride + 1);

        GpuTensor y = alloc_tensor(cout_c, l_out);
        Conv1DParams p{
            static_cast<uint32_t>(x.rows),
            static_cast<uint32_t>(x.cols),
            static_cast<uint32_t>(l_out),
            static_cast<uint32_t>(cout_c),
            static_cast<uint32_t>(K),
            static_cast<uint32_t>(stride),
            static_cast<uint32_t>(pad),
            static_cast<uint32_t>(dil),
            static_cast<uint32_t>(groups),
            static_cast<uint32_t>(w_cin),
            b ? 1u : 0u,
            0u
        };
        hal.dispatch(pipe("conv1d", wgpu_shaders::kConv1D),
                     {x.buf, w->buf, b ? b->buf : hal.dummy_buffer(), y.buf},
                     &p, sizeof(p), grid_1d_256(static_cast<uint32_t>(l_out * cout_c)));
        c.slots[node.out] = y;
    }

    void op_MEAN_POOL(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, 1);
        Dim2Params p{static_cast<uint32_t>(x.rows), static_cast<uint32_t>(x.cols), 0u, 0u};
        hal.dispatch(pipe("mean_pool", wgpu_shaders::kMeanPool), {x.buf, y.buf},
                     &p, sizeof(p), grid_1d_256(static_cast<uint32_t>(x.cols)));
        c.slots[node.out] = y;
    }

    void op_L2_NORM(const OpNode& node, ExecCtx& c) {
        const auto& x   = c.slots.at(node.in0);
        const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
        GpuTensor y     = alloc_tensor(x.cols, x.rows);
        L2NormParams p{static_cast<uint32_t>(x.rows), static_cast<uint32_t>(x.cols), eps, 0u};
        hal.dispatch(pipe("l2_norm", wgpu_shaders::kL2Norm), {x.buf, y.buf},
                     &p, sizeof(p), static_cast<uint32_t>(x.rows), 1u, 1u);
        c.slots[node.out] = y;
    }

    void op_TRANSPOSE(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.rows, x.cols);
        Dim2Params p{static_cast<uint32_t>(x.rows), static_cast<uint32_t>(x.cols), 0u, 0u};
        hal.dispatch(pipe("transpose_2d", wgpu_shaders::kTranspose2D), {x.buf, y.buf},
                     &p, sizeof(p), grid_1d_256(static_cast<uint32_t>(x.numel())));
        c.slots[node.out] = y;
    }

    void op_RESIDUAL_ADD(const OpNode& node, ExecCtx& c) {
        const auto& a = c.slots.at(node.in0);
        const auto& b = c.slots.at(node.in1);
        // Write to fresh output buffer to stay strictly alias-free and preserve saved activations in training
        GpuTensor y = alloc_tensor(a.cols, a.rows);
        dispatch_binary_2d(a.buf, static_cast<uint32_t>(a.rows), static_cast<uint32_t>(a.cols),
                           b.buf, static_cast<uint32_t>(b.rows), static_cast<uint32_t>(b.cols),
                           y.buf, static_cast<uint32_t>(a.rows), static_cast<uint32_t>(a.cols), 0u);
        c.slots[node.out] = y;
    }

    // Qwen4 / Cascade stubs (disallowed in capabilities(); CASCADE_GQA_ATTENTION auto-lowers to GQA_ATTENTION)
    void op_HC_EXPAND(const OpNode&, ExecCtx&) {}
    void op_HC_PRE_MIX(const OpNode&, ExecCtx&) {}
    void op_HC_INJECT(const OpNode&, ExecCtx&) {}
    void op_PLE_LAYER(const OpNode&, ExecCtx&) {}
    void op_GATED_DELTANET(const OpNode&, ExecCtx&) {}
    void op_QSA_ATTENTION(const OpNode&, ExecCtx&) {}
    void op_SPARSE_MOE(const OpNode&, ExecCtx&) {}
    void op_CASCADE_GQA_ATTENTION(const OpNode& node, ExecCtx& c) { op_GQA_ATTENTION(node, c); }

    // Extended 27 primitive ops on WGPU (native + browser WASM)
    void op_TANH(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 4u);
        c.slots[node.out] = y;
    }
    void op_EXP(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 5u);
        c.slots[node.out] = y;
    }
    void op_LOG(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 14u);
        c.slots[node.out] = y;
    }
    void op_SQRT(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 6u);
        c.slots[node.out] = y;
    }
    void op_RSQRT(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 7u);
        c.slots[node.out] = y;
    }
    void op_SQR(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 15u);
        c.slots[node.out] = y;
    }
    void op_ABS(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 16u);
        c.slots[node.out] = y;
    }
    void op_NEG(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 8u);
        c.slots[node.out] = y;
    }
    void op_COS(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 9u);
        c.slots[node.out] = y;
    }
    void op_SIN(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 10u);
        c.slots[node.out] = y;
    }
    void op_CLAMP(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 17u,
                       node.attr.clamp_min, BufferHandle{}, node.attr.clamp_max);
        c.slots[node.out] = y;
    }
    void op_SOFTPLUS(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 18u);
        c.slots[node.out] = y;
    }
    void op_ADD_SCALAR(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        dispatch_unary(x.buf, y.buf, static_cast<uint32_t>(x.numel()), 19u, node.attr.scalar);
        c.slots[node.out] = y;
    }

    void run_reduce(const OpNode& node, ExecCtx& c, uint32_t op_code) {
        const auto& x = c.slots.at(node.in0);
        const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);
        GpuTensor y = axis0 ? alloc_tensor(x.cols, 1) : alloc_tensor(1, x.rows);
        ReduceParams p{
            static_cast<uint32_t>(x.rows),
            static_cast<uint32_t>(x.cols),
            op_code,
            axis0 ? 1u : 0u
        };
        const uint32_t gx = static_cast<uint32_t>(axis0 ? x.cols : x.rows);
        hal.dispatch(pipe("reduce", wgpu_shaders::kReduce), {x.buf, y.buf}, &p, sizeof(p), gx, 1u, 1u);
        c.slots[node.out] = y;
    }
    void op_REDUCE_MEAN(const OpNode& node, ExecCtx& c) { run_reduce(node, c, 0u); }
    void op_REDUCE_SUM(const OpNode& node, ExecCtx& c)  { run_reduce(node, c, 1u); }
    void op_REDUCE_MAX(const OpNode& node, ExecCtx& c)  { run_reduce(node, c, 2u); }

    void op_SOFTMAX(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        GpuTensor y   = alloc_tensor(x.cols, x.rows);
        Dim2Params p{static_cast<uint32_t>(x.rows), static_cast<uint32_t>(x.cols), 0u, 0u};
        const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);
        if (axis0) {
            hal.dispatch(pipe("softmax_axis0", wgpu_shaders::kSoftmaxAxis0), {x.buf, y.buf},
                         &p, sizeof(p), static_cast<uint32_t>(x.cols), 1u, 1u);
        } else {
            hal.dispatch(pipe("softmax", wgpu_shaders::kSoftmax), {x.buf, y.buf},
                         &p, sizeof(p), static_cast<uint32_t>(x.rows), 1u, 1u);
        }
        c.slots[node.out] = y;
    }

    void op_MATMUL(const OpNode& node, ExecCtx& c) {
        const auto& a = c.slots.at(node.in0);
        const auto& b = c.slots.at(node.in1);
        const uint32_t M = static_cast<uint32_t>(a.rows);
        const uint32_t K = static_cast<uint32_t>(a.cols);
        const uint32_t N = static_cast<uint32_t>(node.attr.transpose_b ? b.rows : b.cols);
        GpuTensor y      = alloc_tensor(static_cast<int>(N), static_cast<int>(M));
        dispatch_matmul_f32(a.buf, b.buf, BufferHandle{}, y.buf, M, N, K, false, node.attr.transpose_b);
        c.slots[node.out] = y;
    }

    void op_CONCAT(const OpNode& node, ExecCtx& c) {
        const auto& a = c.slots.at(node.in0);
        const auto& b = c.slots.at(node.in1);
        const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);
        auto concat2 = [&](const GpuTensor& t0, const GpuTensor& t1) -> GpuTensor {
            if (axis0) {
                GpuTensor out = alloc_tensor(t0.cols, t0.rows + t1.rows);
                const size_t b0 = t0.numel() * sizeof(float);
                const size_t b1 = t1.numel() * sizeof(float);
                hal.copy_buffer(t0.buf, 0, out.buf, 0, b0);
                hal.copy_buffer(t1.buf, 0, out.buf, b0, b1);
                return out;
            }
            GpuTensor out = alloc_tensor(t0.cols + t1.cols, t0.rows);
            ConcatParams p{static_cast<uint32_t>(t0.rows), static_cast<uint32_t>(t0.cols),
                           static_cast<uint32_t>(t1.cols), 0u};
            hal.dispatch(pipe("concat_last", wgpu_shaders::kConcatLast), {t0.buf, t1.buf, out.buf},
                         &p, sizeof(p), grid_1d_256(static_cast<uint32_t>(out.numel())));
            return out;
        };
        GpuTensor y = concat2(a, b);
        if (!node.in2.empty()) {
            y = concat2(y, c.slots.at(node.in2));
        }
        c.slots[node.out] = y;
    }

    void op_REPEAT(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const int rep  = node.attr.repeats;
        const int rdim = node.attr.reshape_dim;
        const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);

        if ((rep <= 0 && rdim > 0) || (rep == 1 && rdim > 0 && rdim != x.cols)) {
            const int out_r = std::max(1, static_cast<int>(x.numel()) / rdim);
            GpuTensor y = alloc_tensor(rdim, out_r);
            hal.copy_buffer(x.buf, 0, y.buf, 0, x.numel() * sizeof(float));
            c.slots[node.out] = y;
            return;
        }
        const int k = std::max(1, rep);
        if (!axis0 && rdim > 0 && k > 1 && (x.cols % rdim) == 0) {
            const int n_kv = x.cols / rdim;
            const int n_h  = n_kv * k;
            GpuTensor y    = alloc_tensor(x.cols * k, x.rows);
            RepeatKvParams p{
                static_cast<uint32_t>(x.rows),
                static_cast<uint32_t>(n_h),
                static_cast<uint32_t>(n_kv),
                static_cast<uint32_t>(rdim)
            };
            hal.dispatch(pipe("repeat_kv", wgpu_shaders::kRepeatKv), {x.buf, y.buf},
                         &p, sizeof(p), grid_1d_256(static_cast<uint32_t>(y.numel())));
            c.slots[node.out] = y;
            return;
        }
        GpuTensor y = axis0 ? alloc_tensor(x.cols, x.rows * k) : alloc_tensor(x.cols * k, x.rows);
        RepeatTileParams p{
            static_cast<uint32_t>(x.rows),
            static_cast<uint32_t>(x.cols),
            static_cast<uint32_t>(k),
            axis0 ? 1u : 0u
        };
        hal.dispatch(pipe("repeat_tile", wgpu_shaders::kRepeatTile), {x.buf, y.buf},
                     &p, sizeof(p), grid_1d_256(static_cast<uint32_t>(y.numel())));
        c.slots[node.out] = y;
    }

    void op_WHERE(const OpNode& node, ExecCtx& c) {
        const auto& cond = c.slots.at(node.in0);
        const GpuTensor* tv = node.in1.empty() ? nullptr : &c.slots.at(node.in1);
        const GpuTensor* fv = node.in2.empty() ? nullptr : &c.slots.at(node.in2);
        const int out_r = std::max({cond.rows, tv ? tv->rows : 1, fv ? fv->rows : 1});
        const int out_c = std::max({cond.cols, tv ? tv->cols : 1, fv ? fv->cols : 1});
        GpuTensor y = alloc_tensor(out_c, out_r);
        WhereParams p{
            static_cast<uint32_t>(out_r),
            static_cast<uint32_t>(out_c),
            static_cast<uint32_t>(cond.rows),
            static_cast<uint32_t>(cond.cols),
            static_cast<uint32_t>(tv ? tv->rows : 1),
            static_cast<uint32_t>(tv ? tv->cols : 1),
            static_cast<uint32_t>(fv ? fv->rows : 1),
            static_cast<uint32_t>(fv ? fv->cols : 1),
            tv ? 1u : 0u,
            fv ? 1u : 0u,
            node.attr.scalar,
            0u
        };
        hal.dispatch(pipe("where", wgpu_shaders::kWhere),
                     {cond.buf, tv ? tv->buf : hal.dummy_buffer(), fv ? fv->buf : hal.dummy_buffer(), y.buf},
                     &p, sizeof(p), grid_1d_256(static_cast<uint32_t>(out_r * out_c)));
        c.slots[node.out] = y;
    }

    void op_CONV2D(const OpNode& node, ExecCtx& c) {
        const auto& x      = c.slots.at(node.in0);
        const GpuWeight* w = find_weight(node.weight);
        if (!w) return;
        const GpuWeight* b = node.bias.empty() ? nullptr : find_weight(node.bias);

        int H_in = node.attr.in_h;
        int W_in = node.attr.in_w;
        Grid3D in_g{};
        if (auto git = c.slot_grid_3d.find(node.in0); git != c.slot_grid_3d.end() && git->second.valid()) {
            in_g = git->second;
            if (H_in <= 0 && W_in <= 0) {
                H_in = in_g.h;
                W_in = in_g.w;
            }
        }
        if (H_in <= 0 && W_in <= 0) {
            H_in = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(x.rows)))));
            W_in = std::max(1, x.rows / H_in);
        } else if (H_in <= 0) {
            H_in = std::max(1, x.rows / W_in);
        } else if (W_in <= 0) {
            W_in = std::max(1, x.rows / H_in);
        }
        const int N      = std::max(1, x.rows / std::max(1, H_in * W_in));
        const int C_in   = x.cols;
        const int groups = std::max(1, node.attr.groups);
        const int cin_g  = std::max(1, C_in / groups);
        int w_cin = cin_g, KH = node.attr.kernel_h, KW = node.attr.kernel_w, C_out = w->rows;

        if (w->dims.size() == 4) {
            w_cin = static_cast<int>(w->dims[0]);
            if (KH <= 0) KH = static_cast<int>(w->dims[1]);
            if (KW <= 0) KW = static_cast<int>(w->dims[2]);
            C_out = static_cast<int>(w->dims[3]);
        } else if (w->dims.size() == 3) {
            w_cin = static_cast<int>(w->dims[0]);
            C_out = static_cast<int>(w->dims[2]);
            const int kk = static_cast<int>(w->dims[1]);
            if (KH <= 0 && KW <= 0) {
                KH = (node.attr.kernel_size > 0) ? node.attr.kernel_size
                                                 : std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(kk)))));
                KW = std::max(1, kk / KH);
            } else if (KH <= 0) KH = std::max(1, kk / KW);
            else if (KW <= 0) KW = std::max(1, kk / KH);
        } else if (w->dims.size() == 2) {
            C_out = static_cast<int>(w->dims[1]);
            const int kk = std::max(1, static_cast<int>(w->dims[0]) / std::max(1, cin_g));
            if (KH <= 0 && KW <= 0) {
                KH = (node.attr.kernel_size > 0) ? node.attr.kernel_size
                                                 : std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(kk)))));
                KW = std::max(1, kk / KH);
            } else if (KH <= 0) KH = std::max(1, kk / KW);
            else if (KW <= 0) KW = std::max(1, kk / KH);
        }
        if (KH <= 0) KH = (node.attr.kernel_size > 0) ? node.attr.kernel_size : 1;
        if (KW <= 0) KW = (node.attr.kernel_size > 0) ? node.attr.kernel_size : KH;

        const int st    = std::max(1, node.attr.stride);
        const int pad   = std::max(0, node.attr.padding);
        const int dil   = std::max(1, node.attr.dilation);
        const int H_out = std::max(1, (H_in + 2 * pad - ((KH - 1) * dil + 1)) / st + 1);
        const int W_out = std::max(1, (W_in + 2 * pad - ((KW - 1) * dil + 1)) / st + 1);

        GpuTensor y = alloc_tensor(C_out, N * H_out * W_out);
        Conv2DNhwcParams p{
            static_cast<uint32_t>(N),
            static_cast<uint32_t>(H_in),
            static_cast<uint32_t>(W_in),
            static_cast<uint32_t>(C_in),
            static_cast<uint32_t>(H_out),
            static_cast<uint32_t>(W_out),
            static_cast<uint32_t>(C_out),
            static_cast<uint32_t>(KH),
            static_cast<uint32_t>(KW),
            static_cast<uint32_t>(st),
            static_cast<uint32_t>(pad),
            static_cast<uint32_t>(dil),
            static_cast<uint32_t>(groups),
            static_cast<uint32_t>(w_cin),
            b ? 1u : 0u,
            0u
        };
        hal.dispatch(pipe("conv2d_nhwc", wgpu_shaders::kConv2DNhwc),
                     {x.buf, w->buf, b ? b->buf : hal.dummy_buffer(), y.buf},
                     &p, sizeof(p), grid_1d_256(static_cast<uint32_t>(y.numel())));
        if (in_g.valid()) c.slot_grid_3d[node.out] = Grid3D{in_g.t, H_out, W_out};
        c.slots[node.out] = y;
    }

    void op_GROUP_NORM(const OpNode& node, ExecCtx& c) {
        const auto& x      = c.slots.at(node.in0);
        const GpuWeight* w = node.weight.empty() ? nullptr : find_weight(node.weight);
        const GpuWeight* b = node.bias.empty() ? nullptr : find_weight(node.bias);
        const float eps    = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-5f;
        const int C        = x.cols;
        int G              = (node.attr.groups > 0) ? node.attr.groups : 32;
        if (G > C || (C % G) != 0) {
            G = std::min(G, C);
            while (G > 1 && (C % G) != 0) --G;
        }
        int spatial = 1;
        if (node.attr.in_h > 0 || node.attr.in_w > 0) {
            const int H = (node.attr.in_h > 0) ? node.attr.in_h : std::max(1, x.rows / node.attr.in_w);
            const int W = (node.attr.in_w > 0) ? node.attr.in_w : std::max(1, x.rows / node.attr.in_h);
            const int sp = H * W;
            if (sp > 0 && (x.rows % sp) == 0) spatial = sp;
        } else if (auto git = c.slot_grid_3d.find(node.in0); git != c.slot_grid_3d.end() && git->second.valid()) {
            const int sp = git->second.t * git->second.h * git->second.w;
            if (sp > 0 && (x.rows % sp) == 0) spatial = sp;
        }
        const int N = std::max(1, x.rows / spatial);

        GpuTensor y = alloc_tensor(C, x.rows);
        GroupNormParams p{
            static_cast<uint32_t>(N),
            static_cast<uint32_t>(C),
            static_cast<uint32_t>(spatial),
            static_cast<uint32_t>(G),
            w ? 1u : 0u,
            b ? 1u : 0u,
            eps, 0u
        };
        hal.dispatch(pipe("group_norm_nhwc", wgpu_shaders::kGroupNormNhwc),
                     {x.buf, w ? w->buf : hal.dummy_buffer(), b ? b->buf : hal.dummy_buffer(), y.buf},
                     &p, sizeof(p), static_cast<uint32_t>(G), static_cast<uint32_t>(N), 1u);
        c.slots[node.out] = y;
    }

    void op_SPATIAL_2D(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        int H_in = node.attr.in_h;
        int W_in = node.attr.in_w;
        if (H_in <= 0 && W_in <= 0) {
            H_in = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(x.rows)))));
            W_in = std::max(1, x.rows / H_in);
        } else if (H_in <= 0) {
            H_in = std::max(1, x.rows / W_in);
        } else if (W_in <= 0) {
            W_in = std::max(1, x.rows / H_in);
        }
        const int N = std::max(1, x.rows / std::max(1, H_in * W_in));
        const int C = x.cols;

        int H_out = H_in, W_out = W_in;
        int kh = (node.attr.kernel_h > 0) ? node.attr.kernel_h : ((node.attr.kernel_size > 0) ? node.attr.kernel_size : 2);
        int kw = (node.attr.kernel_w > 0) ? node.attr.kernel_w : ((node.attr.kernel_size > 0) ? node.attr.kernel_size : kh);
        const int st  = std::max(1, node.attr.stride);
        const int pad = std::max(0, node.attr.padding);
        const int sf  = std::max(1, node.attr.scale_factor);
        if (node.attr.spatial_mode == 2) {
            H_out = H_in * sf;
            W_out = W_in * sf;
        } else {
            H_out = std::max(1, (H_in + 2 * pad - kh) / st + 1);
            W_out = std::max(1, (W_in + 2 * pad - kw) / st + 1);
        }

        GpuTensor y = alloc_tensor(C, N * H_out * W_out);
        Spatial2DParams p{
            static_cast<uint32_t>(N),
            static_cast<uint32_t>(H_in),
            static_cast<uint32_t>(W_in),
            static_cast<uint32_t>(C),
            static_cast<uint32_t>(H_out),
            static_cast<uint32_t>(W_out),
            static_cast<uint32_t>(kh),
            static_cast<uint32_t>(kw),
            static_cast<uint32_t>(st),
            static_cast<uint32_t>(pad),
            static_cast<uint32_t>(sf),
            static_cast<uint32_t>(node.attr.spatial_mode)
        };
        hal.dispatch(pipe("spatial_2d", wgpu_shaders::kSpatial2D), {x.buf, y.buf},
                     &p, sizeof(p), grid_1d_256(static_cast<uint32_t>(y.numel())));
        c.slots[node.out] = y;
    }

    static bool resolve_moe_3d_gate_layout(const std::vector<int64_t>& dims,
                                           int                         D,
                                           int                         attr_e,
                                           int&                        out_E,
                                           int&                        out_FF,
                                           bool&                       out_is_gguf) {
        if (dims.size() != 3) return false;
        const int d0 = static_cast<int>(dims[0]);
        const int d1 = static_cast<int>(dims[1]);
        const int d2 = static_cast<int>(dims[2]);
        const bool match_gguf = (d0 == D) && (attr_e <= 0 || d2 == attr_e);
        const bool match_lead = (d1 == D) && (attr_e <= 0 || d0 == attr_e);
        if (match_gguf && (!match_lead || (d2 == attr_e && d1 != D) || (attr_e <= 0 && d1 != D))) {
            out_E       = d2;
            out_FF      = d1;
            out_is_gguf = true;
            return true;
        }
        if (match_lead) {
            out_E       = d0;
            out_FF      = d2;
            out_is_gguf = false;
            return true;
        }
        out_E       = d2;
        out_FF      = d1;
        out_is_gguf = true;
        return true;
    }

    static bool resolve_moe_3d_down_layout(const std::vector<int64_t>& dims,
                                           int                         E,
                                           int                         FF,
                                           int                         D) {
        if (dims.size() != 3) return true;
        if (dims[0] == FF && dims[1] == D && dims[2] == E) return true;
        if (dims[0] == E && dims[1] == FF && dims[2] == D) return false;
        return dims[2] == E;
    }

    void op_TOPK(const OpNode& node, ExecCtx& c) {
        const auto& scores = c.slots.at(node.in0);
        const int rows     = scores.rows;
        const int E        = scores.cols;
        const int K        = std::clamp(node.attr.top_k, 1, std::max(1, E));
        GpuTensor probs    = alloc_tensor(K, rows);
        GpuTensor inds     = alloc_tensor(K, rows);
        TopKParams p{
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(E),
            static_cast<uint32_t>(K),
            node.attr.norm_topk ? 1u : 0u,
            node.attr.routed_scale,
            0u, 0u, 0u
        };
        hal.dispatch(pipe("topk", wgpu_shaders::kTopK), {scores.buf, probs.buf, inds.buf},
                     &p, sizeof(p), static_cast<uint32_t>(rows), 1u, 1u);
        c.slots[node.out] = probs;
        const std::string idx_out = !node.out2.empty()
                                        ? node.out2
                                        : (!node.extra_outs.empty() ? node.extra_outs[0] : std::string());
        if (!idx_out.empty()) {
            c.slots[idx_out] = inds;
        }
    }

    void op_MOE_DISPATCH(const OpNode& node, ExecCtx& c) {
        const auto& x     = c.slots.at(node.in0);
        const auto& probs = c.slots.at(node.in1);
        const auto& inds  = c.slots.at(node.in2);
        const int T       = x.rows;
        const int D       = x.cols;
        const int K       = std::min(probs.cols, inds.cols);
        const int act     = node.attr.moe_act;

        int E = node.attr.n_experts;
        int FF = 0;
        BufferHandle w_gate_buf{}, w_up_buf{}, w_down_buf{};
        bool gate_gguf = true, up_gguf = true, down_gguf = true;
        bool packed_gu = false;
        bool has_up    = false;

        if (node.cache_refs.size() >= 2) {
            const GpuWeight* wg = find_weight(node.weight);
            const GpuWeight* wu = node.cache_refs[0].empty() ? nullptr : find_weight(node.cache_refs[0]);
            const GpuWeight* wd = find_weight(node.cache_refs[1]);
            if (wg && wd) {
                resolve_moe_3d_gate_layout(wg->dims, D, E, E, FF, gate_gguf);
                w_gate_buf = wg->buf;
                if (wu) {
                    int te = E, tff = FF;
                    resolve_moe_3d_gate_layout(wu->dims, D, E, te, tff, up_gguf);
                    w_up_buf = wu->buf;
                    has_up   = true;
                }
                down_gguf  = resolve_moe_3d_down_layout(wd->dims, E, FF, D);
                w_down_buf = wd->buf;
            }
        } else {
            const std::string& pfx = node.weight;
            auto try_packed3 = [&](const std::string& gk, const std::string& uk, const std::string& dk) -> bool {
                const GpuWeight* wg = find_weight(gk);
                const GpuWeight* wd = find_weight(dk);
                if (!wg || !wd) return false;
                const GpuWeight* wu = find_weight(uk);
                resolve_moe_3d_gate_layout(wg->dims, D, E, E, FF, gate_gguf);
                w_gate_buf = wg->buf;
                if (wu) {
                    int te = E, tff = FF;
                    resolve_moe_3d_gate_layout(wu->dims, D, E, te, tff, up_gguf);
                    w_up_buf = wu->buf;
                    has_up   = true;
                }
                down_gguf  = resolve_moe_3d_down_layout(wd->dims, E, FF, D);
                w_down_buf = wd->buf;
                return true;
            };
            if (!try_packed3(pfx + ".gate_proj.weight", pfx + ".up_proj.weight", pfx + ".down_proj.weight") &&
                !try_packed3(pfx + ".switch_mlp.gate_proj.weight", pfx + ".switch_mlp.up_proj.weight", pfx + ".switch_mlp.down_proj.weight")) {
                const GpuWeight* guw = find_weight(pfx + ".gate_up_proj.weight");
                const GpuWeight* dnw = find_weight(pfx + ".down_proj.weight");
                if (guw && dnw) {
                    int ff2 = 0;
                    resolve_moe_3d_gate_layout(guw->dims, D, E, E, ff2, gate_gguf);
                    up_gguf    = gate_gguf;
                    FF         = ff2 / 2;
                    w_gate_buf = guw->buf;
                    w_up_buf   = guw->buf;
                    packed_gu  = true;
                    has_up     = true;
                    down_gguf  = resolve_moe_3d_down_layout(dnw->dims, E, FF, D);
                    w_down_buf = dnw->buf;
                } else {
                    // Pack per-expert 2D weights on GPU once into cached [E, out, in] buffers (zero host readback!)
                    auto pit = packed_moe_cache.find(pfx);
                    if (pit == packed_moe_cache.end()) {
                        std::vector<const GpuWeight*> eg, eu, ed;
                        const int max_probe = (E > 0) ? E : 1024;
                        for (int e = 0; e < max_probe; ++e) {
                            const std::string es = std::to_string(e);
                            const GpuWeight* wg = find_weight(pfx + ".experts." + es + ".gate_proj.weight");
                            const GpuWeight* wu = find_weight(pfx + ".experts." + es + ".up_proj.weight");
                            const GpuWeight* wd = find_weight(pfx + ".experts." + es + ".down_proj.weight");
                            if (!wg) {
                                wg = find_weight(pfx + ".ffn_gate." + es + ".weight");
                                wu = find_weight(pfx + ".ffn_up." + es + ".weight");
                                wd = find_weight(pfx + ".ffn_down." + es + ".weight");
                            }
                            if (!wg || !wd) break;
                            eg.push_back(wg);
                            eu.push_back(wu);
                            ed.push_back(wd);
                        }
                        if (!eg.empty()) {
                            PackedMoeCache pm;
                            pm.E      = static_cast<int>(eg.size());
                            pm.FF     = eg[0]->rows;
                            pm.D      = D;
                            pm.has_up = (eu[0] != nullptr);
                            const size_t gu_each = static_cast<size_t>(pm.FF) * static_cast<size_t>(D) * sizeof(float);
                            const size_t dn_each = static_cast<size_t>(D) * static_cast<size_t>(pm.FF) * sizeof(float);
                            pm.w_gate = hal.create_buffer(gu_each * static_cast<size_t>(pm.E), wgpu_hal::BUF_DEFAULT, "moe_pack_g");
                            pm.w_down = hal.create_buffer(dn_each * static_cast<size_t>(pm.E), wgpu_hal::BUF_DEFAULT, "moe_pack_d");
                            if (pm.has_up) {
                                pm.w_up = hal.create_buffer(gu_each * static_cast<size_t>(pm.E), wgpu_hal::BUF_DEFAULT, "moe_pack_u");
                            }
                            for (int e = 0; e < pm.E; ++e) {
                                hal.copy_buffer(eg[static_cast<size_t>(e)]->buf, 0, pm.w_gate, static_cast<size_t>(e) * gu_each, gu_each);
                                hal.copy_buffer(ed[static_cast<size_t>(e)]->buf, 0, pm.w_down, static_cast<size_t>(e) * dn_each, dn_each);
                                if (pm.has_up && eu[static_cast<size_t>(e)]) {
                                    hal.copy_buffer(eu[static_cast<size_t>(e)]->buf, 0, pm.w_up, static_cast<size_t>(e) * gu_each, gu_each);
                                }
                            }
                            pit = packed_moe_cache.emplace(pfx, pm).first;
                        }
                    }
                    if (pit != packed_moe_cache.end()) {
                        E          = pit->second.E;
                        FF         = pit->second.FF;
                        w_gate_buf = pit->second.w_gate;
                        w_up_buf   = pit->second.w_up;
                        w_down_buf = pit->second.w_down;
                        has_up     = pit->second.has_up;
                        gate_gguf = up_gguf = down_gguf = true;
                    }
                }
            }
        }

        GpuTensor out = alloc_tensor(D, T);
        if (E <= 0 || FF <= 0 || T <= 0 || K <= 0 || !w_gate_buf.valid() || !w_down_buf.valid()) {
            hal.clear_buffer(out.buf, 0, out.numel() * sizeof(float));
            c.slots[node.out] = out;
            return;
        }
        BufferHandle safe_up_buf = has_up && w_up_buf.valid() ? w_up_buf : hal.dummy_buffer();

        if (!node.attr.moe_grouped_gemm) {
            // Unscheduled Reference GPU Execution (2 dispatches: Stage 1 + DownCombine)
            GpuTensor h_tmp = alloc_tensor(FF, T * K);
            MoeRefStage1Params sp{
                static_cast<uint32_t>(T),
                static_cast<uint32_t>(D),
                static_cast<uint32_t>(FF),
                static_cast<uint32_t>(E),
                static_cast<uint32_t>(K),
                static_cast<uint32_t>(act),
                gate_gguf ? 1u : 0u,
                up_gguf ? 1u : 0u,
                packed_gu ? 1u : 0u,
                has_up ? 1u : 0u,
                0u, 0u
            };
            hal.dispatch(pipe("moe_ref_stage1", wgpu_shaders::kMoeRefStage1),
                         {x.buf, inds.buf, w_gate_buf, safe_up_buf, h_tmp.buf},
                         &sp, sizeof(sp), div_ceil_u32(static_cast<uint32_t>(FF), 64u),
                         static_cast<uint32_t>(K), static_cast<uint32_t>(T));

            MoeRefDownParams dp{
                static_cast<uint32_t>(T),
                static_cast<uint32_t>(D),
                static_cast<uint32_t>(FF),
                static_cast<uint32_t>(E),
                static_cast<uint32_t>(K),
                down_gguf ? 1u : 0u,
                0u, 0u
            };
            hal.dispatch(pipe("moe_ref_down_combine", wgpu_shaders::kMoeRefDownCombine),
                         {h_tmp.buf, probs.buf, inds.buf, w_down_buf, out.buf},
                         &dp, sizeof(dp), div_ceil_u32(static_cast<uint32_t>(D), 64u),
                         static_cast<uint32_t>(T), 1u);
            c.slots[node.out] = out;
            return;
        }

        // @optimize(moe) Zero-Readback GPU Token-Bucketed Grouped GEMM with tile_align(block_m) + Weighted Combine
        const uint32_t block_m      = static_cast<uint32_t>(std::max(1, node.attr.moe_block_m));
        const uint32_t total_assign = static_cast<uint32_t>(T * K);
        const uint32_t max_tiles    = std::max<uint32_t>(1u, total_assign / block_m + std::min<uint32_t>(static_cast<uint32_t>(E), total_assign));
        const uint32_t max_m_padded = max_tiles * block_m;

        BufferHandle meta_counts = scratch.acquire(hal, static_cast<size_t>(2 * E) * sizeof(uint32_t));
        BufferHandle tile_expert = scratch.acquire(hal, static_cast<size_t>(max_tiles) * sizeof(uint32_t));
        BufferHandle bucket_tok  = scratch.acquire(hal, static_cast<size_t>(max_m_padded) * sizeof(int32_t));
        BufferHandle inv_pos     = scratch.acquire(hal, static_cast<size_t>(total_assign) * sizeof(uint32_t));
        BufferHandle x_bucket    = scratch.acquire(hal, static_cast<size_t>(max_m_padded) * static_cast<size_t>(D) * sizeof(float));
        BufferHandle h_bucket    = scratch.acquire(hal, static_cast<size_t>(max_m_padded) * static_cast<size_t>(FF) * sizeof(float));
        BufferHandle y_bucket    = scratch.acquire(hal, static_cast<size_t>(max_m_padded) * static_cast<size_t>(D) * sizeof(float));

        MoeBucketParams bp{
            static_cast<uint32_t>(T),
            static_cast<uint32_t>(K),
            static_cast<uint32_t>(E),
            block_m, max_tiles, max_m_padded, 0u, 0u
        };
        hal.dispatch(pipe("moe_build_buckets", wgpu_shaders::kMoeBuildBuckets),
                     {inds.buf, meta_counts, tile_expert, bucket_tok, inv_pos},
                     &bp, sizeof(bp), 1u, 1u, 1u);

        MoeGatherParams gp{max_m_padded, static_cast<uint32_t>(D), 0u, 0u};
        hal.dispatch(pipe("moe_gather", wgpu_shaders::kMoeGather),
                     {x.buf, bucket_tok, x_bucket},
                     &gp, sizeof(gp), grid_1d_256(max_m_padded * static_cast<uint32_t>(D)));

        MoeGroupedGateUpParams gup{
            static_cast<uint32_t>(D),
            static_cast<uint32_t>(FF),
            static_cast<uint32_t>(E),
            block_m,
            static_cast<uint32_t>(act),
            gate_gguf ? 1u : 0u,
            up_gguf ? 1u : 0u,
            packed_gu ? 1u : 0u,
            has_up ? 1u : 0u,
            0u, 0u, 0u
        };
        hal.dispatch(pipe("moe_grouped_gemm_gu_act", wgpu_shaders::kMoeGroupedGemmGateUpAct),
                     {x_bucket, tile_expert, w_gate_buf, safe_up_buf, h_bucket},
                     &gup, sizeof(gup),
                     div_ceil_u32(static_cast<uint32_t>(FF), 16u),
                     div_ceil_u32(block_m, 16u),
                     max_tiles);

        MoeGroupedDownParams gdp{
            static_cast<uint32_t>(D),
            static_cast<uint32_t>(FF),
            static_cast<uint32_t>(E),
            block_m,
            down_gguf ? 1u : 0u,
            0u, 0u, 0u
        };
        hal.dispatch(pipe("moe_grouped_gemm_down", wgpu_shaders::kMoeGroupedGemmDown),
                     {h_bucket, tile_expert, w_down_buf, y_bucket},
                     &gdp, sizeof(gdp),
                     div_ceil_u32(static_cast<uint32_t>(D), 16u),
                     div_ceil_u32(block_m, 16u),
                     max_tiles);

        MoeCombineParams cp{static_cast<uint32_t>(T), static_cast<uint32_t>(D), static_cast<uint32_t>(K), 0u};
        hal.dispatch(pipe("moe_weighted_combine", wgpu_shaders::kMoeWeightedCombine),
                     {y_bucket, probs.buf, inv_pos, out.buf},
                     &cp, sizeof(cp), grid_1d_256(static_cast<uint32_t>(T * D)));

        c.slots[node.out] = out;
    }

    void op_CONV3D(const OpNode& node, ExecCtx& c) {
        const auto& x      = c.slots.at(node.in0);
        const GpuWeight* w = find_weight(node.weight);
        if (!w) return;
        const GpuWeight* b = node.bias.empty() ? nullptr : find_weight(node.bias);

        int T_in = (node.attr.in_t > 0) ? node.attr.in_t : 1;
        int H_in = node.attr.in_h;
        int W_in = node.attr.in_w;
        if (auto git = c.slot_grid_3d.find(node.in0); git != c.slot_grid_3d.end() && git->second.valid()) {
            T_in = git->second.t;
            H_in = git->second.h;
            W_in = git->second.w;
        }
        const int hw = std::max(1, x.rows / std::max(1, T_in));
        if (H_in <= 0 && W_in <= 0) {
            H_in = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(hw)))));
            W_in = std::max(1, hw / H_in);
        } else if (H_in <= 0) H_in = std::max(1, hw / W_in);
        else if (W_in <= 0) W_in = std::max(1, hw / H_in);
        const int N      = std::max(1, x.rows / std::max(1, T_in * H_in * W_in));
        const int C_in   = x.cols;
        const int groups = std::max(1, node.attr.groups);
        int w_cin = std::max(1, C_in / groups);
        int kT = std::max(1, node.attr.kernel_t), kH = std::max(1, node.attr.kernel_h), kW = std::max(1, node.attr.kernel_w);
        int C_out = w->rows;
        if (w->dims.size() == 5) {
            w_cin = static_cast<int>(w->dims[0]);
            kW    = static_cast<int>(w->dims[1]);
            kH    = static_cast<int>(w->dims[2]);
            kT    = static_cast<int>(w->dims[3]);
            C_out = static_cast<int>(w->dims[4]);
        }
        const int st = std::max(1, node.attr.stride_t);
        const int sh = std::max(1, node.attr.stride_h);
        const int sw = std::max(1, node.attr.stride_w);
        const int dil = std::max(1, node.attr.dilation);
        const int pmode = node.attr.pad_mode;
        int pt = std::max(0, node.attr.pad_t);
        int ph = std::max(0, node.attr.pad_h);
        int pw = std::max(0, node.attr.pad_w);
        if (pmode == 2) {
            if (ph <= 0) ph = ((kH - 1) * dil) / 2;
            if (pw <= 0) pw = ((kW - 1) * dil) / 2;
        }
        const int pad_t_tot = (pmode == 2 || pmode == 3) ? ((kT - 1) * dil) : (2 * pt);
        const int pad_h_tot = (pmode == 3) ? 1 : (2 * ph);
        const int pad_w_tot = (pmode == 3) ? 1 : (2 * pw);
        const int T_out = std::max(1, (T_in + pad_t_tot - ((kT - 1) * dil + 1)) / st + 1);
        const int H_out = std::max(1, (H_in + pad_h_tot - ((kH - 1) * dil + 1)) / sh + 1);
        const int W_out = std::max(1, (W_in + pad_w_tot - ((kW - 1) * dil + 1)) / sw + 1);

        GpuTensor y = alloc_tensor(C_out, N * T_out * H_out * W_out);
        Conv3DParams p{
            static_cast<uint32_t>(N), static_cast<uint32_t>(T_in), static_cast<uint32_t>(H_in), static_cast<uint32_t>(W_in),
            static_cast<uint32_t>(C_in), static_cast<uint32_t>(T_out), static_cast<uint32_t>(H_out), static_cast<uint32_t>(W_out),
            static_cast<uint32_t>(C_out), static_cast<uint32_t>(kT), static_cast<uint32_t>(kH), static_cast<uint32_t>(kW),
            static_cast<uint32_t>(st), static_cast<uint32_t>(sh), static_cast<uint32_t>(sw), static_cast<uint32_t>(dil),
            static_cast<uint32_t>(pt), static_cast<uint32_t>(ph), static_cast<uint32_t>(pw), static_cast<uint32_t>(pmode),
            static_cast<uint32_t>(groups), static_cast<uint32_t>(w_cin), b ? 1u : 0u, 0u
        };
        hal.dispatch(pipe("conv3d", wgpu_shaders::kConv3D),
                     {x.buf, w->buf, b ? b->buf : hal.dummy_buffer(), y.buf},
                     &p, sizeof(p), grid_1d_256(static_cast<uint32_t>(y.numel())));
        c.slot_grid_3d[node.out] = Grid3D{T_out, H_out, W_out};
        c.slots[node.out] = y;
    }

    void op_DEPTH_TO_SPACE_3D(const OpNode& node, ExecCtx& c) {
        const auto& x = c.slots.at(node.in0);
        const int ut = std::max(1, node.attr.up_t);
        const int uh = std::max(1, node.attr.up_h);
        const int uw = std::max(1, node.attr.up_w);
        const int drop_t = std::max(0, node.attr.drop_t);
        const int mode = node.attr.spatial_mode;
        int T = (node.attr.in_t > 0) ? node.attr.in_t : 1;
        int H = node.attr.in_h, W = node.attr.in_w;
        if (auto git = c.slot_grid_3d.find(node.in0); git != c.slot_grid_3d.end() && git->second.valid()) {
            T = git->second.t; H = git->second.h; W = git->second.w;
        }
        const int hw = std::max(1, x.rows / std::max(1, T));
        if (H <= 0 && W <= 0) {
            H = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(hw)))));
            W = std::max(1, hw / H);
        } else if (H <= 0) H = std::max(1, hw / W);
        else if (W <= 0) W = std::max(1, hw / H);
        const int N = std::max(1, x.rows / std::max(1, T * H * W));
        const int C_out = std::max(1, x.cols / (ut * uh * uw));
        const int T_out = std::max(1, T * ut - drop_t);
        const int H_out = H * uh, W_out = W * uw;
        GpuTensor y = alloc_tensor(C_out, N * T_out * H_out * W_out);
        DepthToSpace3DParams p{
            static_cast<uint32_t>(N), static_cast<uint32_t>(T), static_cast<uint32_t>(H), static_cast<uint32_t>(W),
            static_cast<uint32_t>(x.cols), static_cast<uint32_t>(C_out), static_cast<uint32_t>(ut), static_cast<uint32_t>(uh),
            static_cast<uint32_t>(uw), static_cast<uint32_t>(drop_t), static_cast<uint32_t>(mode), static_cast<uint32_t>(T_out)
        };
        hal.dispatch(pipe("depth_to_space_3d", wgpu_shaders::kDepthToSpace3D), {x.buf, y.buf},
                     &p, sizeof(p), grid_1d_256(static_cast<uint32_t>(y.numel())));
        c.slot_grid_3d[node.out] = Grid3D{T_out, H_out, W_out};
        c.slots[node.out] = y;
    }

    void op_CONV_TRANSPOSE_1D(const OpNode& node, ExecCtx& c) {
        const auto& x      = c.slots.at(node.in0);
        const GpuWeight* w = find_weight(node.weight);
        if (!w) return;
        const GpuWeight* b = node.bias.empty() ? nullptr : find_weight(node.bias);
        const int B = (c.num_batches > 1 && (x.rows % c.num_batches) == 0) ? c.num_batches : 1;
        const int L_in = std::max(1, x.rows / B);
        int w_cin = x.cols, K = 1, C_out = w->rows;
        if (w->dims.size() == 3) {
            w_cin = static_cast<int>(w->dims[0]);
            K     = static_cast<int>(w->dims[1]);
            C_out = static_cast<int>(w->dims[2]);
        }
        const int st = std::max(1, node.attr.stride);
        const int pad = std::max(0, node.attr.padding);
        const int dil = std::max(1, node.attr.dilation);
        const int groups = std::max(1, node.attr.groups);
        const int L_out = std::max(1, (L_in - 1) * st - 2 * pad + dil * (K - 1) + 1);
        GpuTensor y = alloc_tensor(C_out, B * L_out);
        ConvTranspose1DParams p{
            static_cast<uint32_t>(B), static_cast<uint32_t>(L_in), static_cast<uint32_t>(x.cols), static_cast<uint32_t>(L_out),
            static_cast<uint32_t>(C_out), static_cast<uint32_t>(K), static_cast<uint32_t>(st), static_cast<uint32_t>(pad),
            static_cast<uint32_t>(dil), static_cast<uint32_t>(groups), static_cast<uint32_t>(w_cin), b ? 1u : 0u
        };
        hal.dispatch(pipe("conv_transpose1d", wgpu_shaders::kConvTranspose1D),
                     {x.buf, w->buf, b ? b->buf : hal.dummy_buffer(), y.buf},
                     &p, sizeof(p), grid_1d_256(static_cast<uint32_t>(y.numel())));
        c.slots[node.out] = y;
    }

    void op_SNAKE_BETA(const OpNode& node, ExecCtx& c) {
        const auto& x        = c.slots.at(node.in0);
        const GpuWeight* aw  = find_weight(node.weight);
        const GpuWeight* bw  = find_weight(node.bias);
        if (!aw || !bw) return;
        const GpuWeight* ufw = node.aux_weight.empty()  ? nullptr : find_weight(node.aux_weight);
        const GpuWeight* dfw = node.aux_weight2.empty() ? nullptr : find_weight(node.aux_weight2);
        const int B = (c.num_batches > 1 && (x.rows % c.num_batches) == 0) ? c.num_batches : 1;
        const int L = std::max(1, x.rows / B);
        const int C = x.cols;
        const bool has_aa = (ufw != nullptr && dfw != nullptr);

        GpuTensor cur = x;
        if (has_aa) {
            const int ku = static_cast<int>(ufw->numel);
            const int pad_u = std::max(0, ku / 2 - 1);
            const int trim  = std::max(0, ku + ku / 4);
            const int L_up_raw = (L + 2 * pad_u - 1) * 2 + ku;
            const int L_up = std::max(1, L_up_raw - 2 * trim);
            GpuTensor up = alloc_tensor(C, B * L_up);
            SnakeUpDown1DParams up_p{
                static_cast<uint32_t>(B), static_cast<uint32_t>(L), static_cast<uint32_t>(C), static_cast<uint32_t>(L_up),
                static_cast<uint32_t>(ku), 0u, static_cast<uint32_t>(pad_u), static_cast<uint32_t>(trim)
            };
            hal.dispatch(pipe("snake_up_down_1d", wgpu_shaders::kSnakeUpDown1D),
                         {x.buf, ufw->buf, up.buf}, &up_p, sizeof(up_p), grid_1d_256(static_cast<uint32_t>(up.numel())));
            cur = up;
        }
        GpuTensor act = alloc_tensor(C, cur.rows);
        SnakeBetaCoreParams cp{static_cast<uint32_t>(cur.rows), static_cast<uint32_t>(C), 0u, 0u};
        hal.dispatch(pipe("snake_beta_core", wgpu_shaders::kSnakeBetaCore),
                     {cur.buf, aw->buf, bw->buf, act.buf}, &cp, sizeof(cp), grid_1d_256(static_cast<uint32_t>(act.numel())));
        if (has_aa) {
            const int kd = static_cast<int>(dfw->numel);
            const int pl = std::max(0, kd / 2 - 1);
            const int pr = std::max(0, kd / 2);
            const int L_cur = std::max(1, act.rows / B);
            const int L_out = std::max(1, (L_cur + pl + pr - kd) / 2 + 1);
            GpuTensor out = alloc_tensor(C, B * L_out);
            SnakeUpDown1DParams dn_p{
                static_cast<uint32_t>(B), static_cast<uint32_t>(L_cur), static_cast<uint32_t>(C), static_cast<uint32_t>(L_out),
                static_cast<uint32_t>(kd), 1u, static_cast<uint32_t>(pl), 0u
            };
            hal.dispatch(pipe("snake_up_down_1d", wgpu_shaders::kSnakeUpDown1D),
                         {act.buf, dfw->buf, out.buf}, &dn_p, sizeof(dn_p), grid_1d_256(static_cast<uint32_t>(out.numel())));
            c.slots[node.out] = out;
        } else {
            c.slots[node.out] = act;
        }
    }

    void op_APPLY_ROPE(const OpNode& node, ExecCtx& c) {
        const auto& x     = c.slots.at(node.in0);
        const auto& cos_t = c.slots.at(node.in1);
        const auto& sin_t = c.slots.at(node.in2);
        const int S = x.rows, D = x.cols;
        const int hd = (node.attr.head_dim > 0) ? node.attr.head_dim
                                                : ((node.attr.n_head > 0) ? std::max(1, D / node.attr.n_head) : D);
        const int H = std::max(1, D / std::max(1, hd));
        int half = 0;
        if (node.attr.rope_rotary > 0.0f && node.attr.rope_rotary < 1.0f) {
            half = std::max(1, static_cast<int>(std::lround(static_cast<float>(hd) * node.attr.rope_rotary)) / 2);
        } else if (cos_t.cols <= hd / 2) {
            half = cos_t.cols;
        } else if ((cos_t.cols % H) == 0 && (cos_t.cols / H) <= hd / 2) {
            half = cos_t.cols / H;
        } else {
            half = std::max(1, hd / 2);
        }
        half = std::min(half, hd / 2);
        const uint32_t per_head = (cos_t.cols == H * half && H > 1) ? 1u : 0u;
        GpuTensor y = alloc_tensor(D, S);
        ApplyRopeParams p{
            static_cast<uint32_t>(S), static_cast<uint32_t>(H), static_cast<uint32_t>(hd), static_cast<uint32_t>(half),
            static_cast<uint32_t>(cos_t.cols), per_head, node.attr.rope_interleaved ? 1u : 0u, static_cast<uint32_t>(cos_t.rows)
        };
        hal.dispatch(pipe("apply_rope", wgpu_shaders::kApplyRope),
                     {x.buf, cos_t.buf, sin_t.buf, y.buf}, &p, sizeof(p), grid_1d_256(static_cast<uint32_t>(y.numel())));
        c.slots[node.out] = y;
    }

    void op_ADALN_MODULATE(const OpNode& node, ExecCtx& c) {
        const auto& x      = c.slots.at(node.in0);
        const GpuTensor* m = (!node.in1.empty() && c.slots.count(node.in1)) ? &c.slots.at(node.in1) : nullptr;
        const GpuTensor* ix= (!node.in2.empty() && c.slots.count(node.in2)) ? &c.slots.at(node.in2) : nullptr;
        const GpuWeight* w = node.weight.empty() ? nullptr : find_weight(node.weight);
        const int sst_rows = (w && x.cols > 0) ? static_cast<int>(w->numel / static_cast<size_t>(x.cols)) : 0;
        GpuTensor y = alloc_tensor(x.cols, x.rows);
        AdaLnModParams p{
            static_cast<uint32_t>(x.rows), static_cast<uint32_t>(x.cols),
            m ? static_cast<uint32_t>(m->rows) : 0u, m ? static_cast<uint32_t>(m->cols) : 0u,
            ix ? static_cast<uint32_t>(ix->rows) : 0u, m ? 1u : 0u, ix ? 1u : 0u, w ? 1u : 0u,
            static_cast<uint32_t>(std::max(0, node.attr.mod_scale_off)),
            static_cast<int32_t>(node.attr.mod_shift_off),
            static_cast<uint32_t>(sst_rows), 0u
        };
        hal.dispatch(pipe("adaln_modulate", wgpu_shaders::kAdaLnModulate),
                     {x.buf, m ? m->buf : hal.dummy_buffer(), ix ? ix->buf : hal.dummy_buffer(),
                      w ? w->buf : hal.dummy_buffer(), y.buf},
                     &p, sizeof(p), grid_1d_256(static_cast<uint32_t>(y.numel())));
        c.slots[node.out] = y;
    }

    // Dynamic Cached Single-Dispatch WGSL Kernel for FusedStepKind::FusedMoeRouterTopK
    // Fuses router scoring chain (softmax / sigmoid + bias / scale / softcap / pointwise) + Top-K in ONE GPU dispatch!
    void exec_fused_moe_router_topk(const CompiledIR& compiled, const FusedExecStep& step, ExecCtx& c) {
        const auto& ops     = compiled.ir.ops;
        const auto& first   = ops[static_cast<size_t>(step.op_begin)];
        const auto& topk_nd = ops[static_cast<size_t>(step.op_end - 1)];
        const auto& x       = c.slots.at(first.in0);
        const int   rows    = x.rows;
        const int   E       = x.cols;
        const int   K       = std::clamp(topk_nd.attr.top_k, 1, std::max(1, E));

        if (E > 512 || K > 64) {
            for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                c.op_idx = static_cast<size_t>(oi);
                dispatch_op(*this, ops[static_cast<size_t>(oi)], c);
            }
            return;
        }

        GpuTensor probs = alloc_tensor(K, rows);
        GpuTensor inds  = alloc_tensor(K, rows);

        FusedRouterTopKParams params{};
        params.rows         = static_cast<uint32_t>(rows);
        params.E            = static_cast<uint32_t>(E);
        params.K            = static_cast<uint32_t>(K);
        params.norm_topk    = topk_nd.attr.norm_topk ? 1u : 0u;
        params.routed_scale = topk_nd.attr.routed_scale;

        std::unordered_map<std::string, int> weight_slot;
        std::vector<BufferHandle>            weight_bufs;
        std::vector<bool>                    weight_is_scalar;
        int                                  const_idx = 0;

        auto bind_weight = [&](const std::string& wname) -> int {
            auto it = weight_slot.find(wname);
            if (it != weight_slot.end()) return it->second;
            const GpuWeight* gw = find_weight(wname);
            if (!gw) return -1;
            const int idx = static_cast<int>(weight_bufs.size());
            weight_slot[wname] = idx;
            weight_bufs.push_back(gw->buf);
            weight_is_scalar.push_back(gw->numel <= 1u);
            return idx;
        };

        auto emit_const = [&](float val, std::string& key_out) -> std::string {
            if (const_idx < 16) {
                const int ci = const_idx++;
                params.c[ci] = val;
                static constexpr const char kComp[4] = {'x', 'y', 'z', 'w'};
                return std::string("params.c") + std::to_string(ci / 4) + "." + kComp[ci % 4];
            }
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(val));
            std::string s(buf);
            if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
                s += ".0";
            }
            key_out += "#" + s;
            return s;
        };

        std::string key = "frouter_topk";
        std::ostringstream body;

        for (int oi = step.op_begin; oi < step.op_end - 1; ++oi) {
            const auto& nd = ops[static_cast<size_t>(oi)];
            key += "_" + std::to_string(static_cast<int>(nd.op));
            auto w_expr = [&](const std::string& wname) -> std::string {
                const int wi = bind_weight(wname);
                if (wi < 0) return "0.0";
                const bool is_sc = weight_is_scalar[static_cast<size_t>(wi)];
                key += (is_sc ? "s" : "v") + std::to_string(wi);
                return "w" + std::to_string(wi) + (is_sc ? "[0u]" : "[e]");
            };

            if (nd.op == OpType::SOFTMAX) {
                body << "    {\n"
                     << "        var lmax: f32 = -3.4028234e38;\n"
                     << "        var e: u32 = lid.x;\n"
                     << "        while (e < E) { lmax = max(lmax, smem_scores[e]); e = e + 64u; }\n"
                     << "        smem_val[lid.x] = lmax;\n"
                     << "        workgroupBarrier();\n"
                     << "        for (var s: u32 = 32u; s > 0u; s = s >> 1u) {\n"
                     << "            if (lid.x < s) { smem_val[lid.x] = max(smem_val[lid.x], smem_val[lid.x + s]); }\n"
                     << "            workgroupBarrier();\n"
                     << "        }\n"
                     << "        let rmax = smem_val[0];\n"
                     << "        var lsum: f32 = 0.0;\n"
                     << "        e = lid.x;\n"
                     << "        while (e < E) {\n"
                     << "            let ev = exp(smem_scores[e] - rmax);\n"
                     << "            smem_scores[e] = ev;\n"
                     << "            lsum = lsum + ev;\n"
                     << "            e = e + 64u;\n"
                     << "        }\n"
                     << "        smem_val[lid.x] = lsum;\n"
                     << "        workgroupBarrier();\n"
                     << "        for (var s: u32 = 32u; s > 0u; s = s >> 1u) {\n"
                     << "            if (lid.x < s) { smem_val[lid.x] = smem_val[lid.x] + smem_val[lid.x + s]; }\n"
                     << "            workgroupBarrier();\n"
                     << "        }\n"
                     << "        let inv_s = select(0.0, 1.0 / smem_val[0], smem_val[0] > 0.0);\n"
                     << "        e = lid.x;\n"
                     << "        while (e < E) { smem_scores[e] = smem_scores[e] * inv_s; e = e + 64u; }\n"
                     << "        workgroupBarrier();\n"
                     << "    }\n";
                continue;
            }

            body << "    {\n"
                 << "        var e: u32 = lid.x;\n"
                 << "        while (e < E) {\n"
                 << "            var v: f32 = smem_scores[e];\n";
            switch (nd.op) {
                case OpType::RELU:       body << "            v = max(v, 0.0);\n"; break;
                case OpType::GELU:       body << "            { let gc = 0.7978845608 * (v + 0.044715 * v * v * v); v = 0.5 * v * (1.0 + tanh(clamp(gc, -15.0, 15.0))); }\n"; break;
                case OpType::SILU:       body << "            v = v / (1.0 + exp(-clamp(v, -80.0, 80.0)));\n"; break;
                case OpType::SIGMOID:    body << "            v = 1.0 / (1.0 + exp(-clamp(v, -80.0, 80.0)));\n"; break;
                case OpType::TANH:       body << "            v = tanh(clamp(v, -15.0, 15.0));\n"; break;
                case OpType::EXP:        body << "            v = exp(v);\n"; break;
                case OpType::LOG:        body << "            v = log(max(v, 1.0e-20));\n"; break;
                case OpType::SQRT:       body << "            v = sqrt(max(v, 0.0));\n"; break;
                case OpType::RSQRT:      body << "            v = inverseSqrt(max(v, 1.0e-20));\n"; break;
                case OpType::SQR:        body << "            v = v * v;\n"; break;
                case OpType::ABS:        body << "            v = abs(v);\n"; break;
                case OpType::NEG:        body << "            v = -v;\n"; break;
                case OpType::COS:        body << "            v = cos(v);\n"; break;
                case OpType::SIN:        body << "            v = sin(v);\n"; break;
                case OpType::CLAMP: {
                    const std::string lo = emit_const(nd.attr.clamp_min, key);
                    const std::string hi = emit_const(nd.attr.clamp_max, key);
                    body << "            v = clamp(v, " << lo << ", " << hi << ");\n";
                    break;
                }
                case OpType::SOFTPLUS:   body << "            v = select(log(1.0 + exp(min(v, 20.0))), v, v > 20.0);\n"; break;
                case OpType::ADD_SCALAR: {
                    const std::string sc = emit_const(nd.attr.scalar, key);
                    body << "            v = v + " << sc << ";\n";
                    break;
                }
                case OpType::SCALE: {
                    if (!nd.weight.empty()) body << "            v = v * " << w_expr(nd.weight) << ";\n";
                    else body << "            v = v * " << emit_const(nd.attr.scale, key) << ";\n";
                    break;
                }
                case OpType::LOGIT_SOFTCAP: {
                    const std::string cap = emit_const((nd.attr.softcap > 0.0f) ? nd.attr.softcap : 30.0f, key);
                    body << "            v = " << cap << " * tanh(v / " << cap << ");\n";
                    break;
                }
                case OpType::EW_ADD: body << "            v = v + " << w_expr(nd.weight) << ";\n"; break;
                case OpType::EW_SUB: body << "            v = v - " << w_expr(nd.weight) << ";\n"; break;
                case OpType::EW_MUL: body << "            v = v * " << w_expr(nd.weight) << ";\n"; break;
                case OpType::EW_DIV: body << "            v = v / " << w_expr(nd.weight) << ";\n"; break;
                default: break;
            }
            body << "            smem_scores[e] = v;\n"
                 << "            e = e + 64u;\n"
                 << "        }\n"
                 << "        workgroupBarrier();\n"
                 << "    }\n";
        }

        std::ostringstream wgsl;
        wgsl << "struct Params {\n"
             << "    rows: u32, E: u32, K: u32, norm_topk: u32,\n"
             << "    routed_scale: f32, pad0: u32, pad1: u32, pad2: u32,\n"
             << "    c0: vec4<f32>, c1: vec4<f32>, c2: vec4<f32>, c3: vec4<f32>,\n"
             << "};\n"
             << "@group(0) @binding(0) var<uniform> params: Params;\n"
             << "@group(0) @binding(1) var<storage, read> x: array<f32>;\n"
             << "@group(0) @binding(2) var<storage, read_write> out_probs: array<f32>;\n"
             << "@group(0) @binding(3) var<storage, read_write> out_idx: array<f32>;\n";
        for (size_t wi = 0; wi < weight_bufs.size(); ++wi) {
            wgsl << "@group(0) @binding(" << (4 + wi) << ") var<storage, read> w" << wi << ": array<f32>;\n";
        }
        wgsl << "\nvar<workgroup> smem_scores: array<f32, 512>;\n"
             << "var<workgroup> smem_val: array<f32, 64>;\n"
             << "var<workgroup> smem_idx: array<u32, 64>;\n"
             << "var<workgroup> smem_sel_val: array<f32, 64>;\n"
             << "var<workgroup> smem_sel_idx: array<u32, 64>;\n\n"
             << "@compute @workgroup_size(64)\n"
             << "fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {\n"
             << "    let r = wg.x;\n"
             << "    let E = min(params.E, 512u);\n"
             << "    let K = min(params.K, 64u);\n"
             << "    let row_off = r * params.E;\n"
             << "    var ld: u32 = lid.x;\n"
             << "    while (ld < E) { smem_scores[ld] = x[row_off + ld]; ld = ld + 64u; }\n"
             << "    workgroupBarrier();\n"
             << body.str()
             << "    for (var k: u32 = 0u; k < K; k = k + 1u) {\n"
             << "        var best_v: f32 = -3.4028234e38;\n"
             << "        var best_e: u32 = 0xFFFFFFFFu;\n"
             << "        var e: u32 = lid.x;\n"
             << "        while (e < E) {\n"
             << "            var already = false;\n"
             << "            for (var p: u32 = 0u; p < k; p = p + 1u) { if (smem_sel_idx[p] == e) { already = true; } }\n"
             << "            if (!already) {\n"
             << "                let v = smem_scores[e];\n"
             << "                if (best_e == 0xFFFFFFFFu || v > best_v || (v == best_v && e < best_e)) { best_v = v; best_e = e; }\n"
             << "            }\n"
             << "            e = e + 64u;\n"
             << "        }\n"
             << "        smem_val[lid.x] = best_v;\n"
             << "        smem_idx[lid.x] = best_e;\n"
             << "        workgroupBarrier();\n"
             << "        for (var s: u32 = 32u; s > 0u; s = s >> 1u) {\n"
             << "            if (lid.x < s) {\n"
             << "                let va = smem_val[lid.x]; let ia = smem_idx[lid.x];\n"
             << "                let vb = smem_val[lid.x + s]; let ib = smem_idx[lid.x + s];\n"
             << "                let take_b = (ib != 0xFFFFFFFFu) && ((ia == 0xFFFFFFFFu) || (vb > va) || (vb == va && ib < ia));\n"
             << "                if (take_b) { smem_val[lid.x] = vb; smem_idx[lid.x] = ib; }\n"
             << "            }\n"
             << "            workgroupBarrier();\n"
             << "        }\n"
             << "        if (lid.x == 0u) {\n"
             << "            smem_sel_val[k] = select(smem_val[0], 0.0, smem_idx[0] == 0xFFFFFFFFu);\n"
             << "            smem_sel_idx[k] = select(smem_idx[0], 0u, smem_idx[0] == 0xFFFFFFFFu);\n"
             << "        }\n"
             << "        workgroupBarrier();\n"
             << "    }\n"
             << "    var sum_v: f32 = 0.0;\n"
             << "    for (var k: u32 = 0u; k < K; k = k + 1u) { sum_v = sum_v + smem_sel_val[k]; }\n"
             << "    if (lid.x < K) {\n"
             << "        var w = smem_sel_val[lid.x];\n"
             << "        if (params.norm_topk != 0u) { w = select(1.0 / f32(max(1u, K)), w / sum_v, sum_v > 1.0e-12); }\n"
             << "        out_probs[r * K + lid.x] = w * params.routed_scale;\n"
             << "        out_idx[r * K + lid.x]   = f32(smem_sel_idx[lid.x]);\n"
             << "    }\n"
             << "}\n";

        const std::string wgsl_src = wgsl.str();
        PipelineHandle ph = hal.get_or_create_pipeline(key, wgsl_src.c_str(), "main");
        std::vector<BufferHandle> bufs;
        bufs.reserve(3 + weight_bufs.size());
        bufs.push_back(x.buf);
        bufs.push_back(probs.buf);
        bufs.push_back(inds.buf);
        for (const auto& wb : weight_bufs) bufs.push_back(wb);
        hal.dispatch(ph, bufs, &params, sizeof(params), static_cast<uint32_t>(rows), 1u, 1u);

        c.slots[topk_nd.out] = probs;
        const std::string idx_out = !topk_nd.out2.empty()
                                        ? topk_nd.out2
                                        : (!topk_nd.extra_outs.empty() ? topk_nd.extra_outs[0] : std::string());
        if (!idx_out.empty()) {
            c.slots[idx_out] = inds;
        }
    }

    // Dynamic Cached WGSL Pointwise Shader Fusion for FusedStepKind::FusedElemChain
    // Evaluates an arbitrary chain of single-input pointwise ops (+ up to 4 1D/scalar weights)
    // entirely in registers in ONE GPU compute dispatch! Works identically on Native & WASM WebGPU.
    void exec_fused_elem_chain(const CompiledIR& compiled, const FusedExecStep& step, ExecCtx& c) {
        const auto& ops   = compiled.ir.ops;
        const auto& first = ops[static_cast<size_t>(step.op_begin)];
        const auto& last  = ops[static_cast<size_t>(step.op_end - 1)];
        const auto& x     = c.slots.at(first.in0);
        GpuTensor   y     = alloc_tensor(x.cols, x.rows);

        ElemChainParams params{};
        params.n    = static_cast<uint32_t>(x.numel());
        params.cols = static_cast<uint32_t>(std::max(1, x.cols));

        std::unordered_map<std::string, int> weight_slot;
        std::vector<BufferHandle>            weight_bufs;
        std::vector<bool>                    weight_is_scalar;
        int                                  const_idx = 0;

        auto bind_weight = [&](const std::string& wname) -> int {
            auto it = weight_slot.find(wname);
            if (it != weight_slot.end()) return it->second;
            const GpuWeight* gw = find_weight(wname);
            if (!gw) return -1;
            const int idx = static_cast<int>(weight_bufs.size());
            weight_slot[wname] = idx;
            weight_bufs.push_back(gw->buf);
            weight_is_scalar.push_back(gw->numel <= 1u);
            return idx;
        };

        auto emit_const = [&](float val, std::string& key_out) -> std::string {
            if (const_idx < 16) {
                const int ci = const_idx++;
                params.c[ci] = val;
                static constexpr const char kComp[4] = {'x', 'y', 'z', 'w'};
                return std::string("params.c") + std::to_string(ci / 4) + "." + kComp[ci % 4];
            }
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(val));
            std::string s(buf);
            if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
                s += ".0";
            }
            key_out += "#" + s;
            return s;
        };

        std::string key = "fchain";
        std::ostringstream body;
        bool need_col = false;

        for (int oi = step.op_begin; oi < step.op_end; ++oi) {
            const auto& nd = ops[static_cast<size_t>(oi)];
            key += "_" + std::to_string(static_cast<int>(nd.op));
            auto w_expr = [&](const std::string& wname) -> std::string {
                const int wi = bind_weight(wname);
                if (wi < 0) return "0.0";
                const bool is_sc = weight_is_scalar[static_cast<size_t>(wi)];
                key += (is_sc ? "s" : "v") + std::to_string(wi);
                if (!is_sc) need_col = true;
                return "w" + std::to_string(wi) + (is_sc ? "[0u]" : "[c]");
            };

            switch (nd.op) {
                case OpType::RELU:
                    body << "        v = max(v, 0.0);\n";
                    break;
                case OpType::GELU:
                    body << "        { let gc = 0.7978845608 * (v + 0.044715 * v * v * v); "
                            "v = 0.5 * v * (1.0 + tanh(clamp(gc, -15.0, 15.0))); }\n";
                    break;
                case OpType::SILU:
                    body << "        v = v / (1.0 + exp(-clamp(v, -80.0, 80.0)));\n";
                    break;
                case OpType::SIGMOID:
                    body << "        v = 1.0 / (1.0 + exp(-clamp(v, -80.0, 80.0)));\n";
                    break;
                case OpType::TANH:
                    body << "        v = tanh(clamp(v, -15.0, 15.0));\n";
                    break;
                case OpType::EXP:
                    body << "        v = exp(v);\n";
                    break;
                case OpType::LOG:
                    body << "        v = log(max(v, 1.0e-20));\n";
                    break;
                case OpType::SQRT:
                    body << "        v = sqrt(max(v, 0.0));\n";
                    break;
                case OpType::RSQRT:
                    body << "        v = inverseSqrt(max(v, 1.0e-20));\n";
                    break;
                case OpType::SQR:
                    body << "        v = v * v;\n";
                    break;
                case OpType::ABS:
                    body << "        v = abs(v);\n";
                    break;
                case OpType::NEG:
                    body << "        v = -v;\n";
                    break;
                case OpType::COS:
                    body << "        v = cos(v);\n";
                    break;
                case OpType::SIN:
                    body << "        v = sin(v);\n";
                    break;
                case OpType::CLAMP: {
                    const std::string lo = emit_const(nd.attr.clamp_min, key);
                    const std::string hi = emit_const(nd.attr.clamp_max, key);
                    body << "        v = clamp(v, " << lo << ", " << hi << ");\n";
                    break;
                }
                case OpType::SOFTPLUS:
                    body << "        v = select(log(1.0 + exp(min(v, 20.0))), v, v > 20.0);\n";
                    break;
                case OpType::ADD_SCALAR: {
                    const std::string sc = emit_const(nd.attr.scalar, key);
                    body << "        v = v + " << sc << ";\n";
                    break;
                }
                case OpType::SCALE: {
                    if (!nd.weight.empty()) {
                        body << "        v = v * " << w_expr(nd.weight) << ";\n";
                    } else {
                        const std::string sc = emit_const(nd.attr.scale, key);
                        body << "        v = v * " << sc << ";\n";
                    }
                    break;
                }
                case OpType::EW_ADD:
                    body << "        v = v + " << w_expr(nd.weight) << ";\n";
                    break;
                case OpType::EW_SUB:
                    body << "        v = v - " << w_expr(nd.weight) << ";\n";
                    break;
                case OpType::EW_MUL:
                    body << "        v = v * " << w_expr(nd.weight) << ";\n";
                    break;
                case OpType::EW_DIV:
                    body << "        v = v / " << w_expr(nd.weight) << ";\n";
                    break;
                default:
                    break;
            }
        }

        std::ostringstream wgsl;
        wgsl << "struct Params {\n"
             << "    n: u32,\n"
             << "    cols: u32,\n"
             << "    pad0: u32,\n"
             << "    pad1: u32,\n"
             << "    c0: vec4<f32>,\n"
             << "    c1: vec4<f32>,\n"
             << "    c2: vec4<f32>,\n"
             << "    c3: vec4<f32>,\n"
             << "};\n"
             << "@group(0) @binding(0) var<uniform> params: Params;\n"
             << "@group(0) @binding(1) var<storage, read> x: array<f32>;\n"
             << "@group(0) @binding(2) var<storage, read_write> y: array<f32>;\n";
        for (size_t wi = 0; wi < weight_bufs.size(); ++wi) {
            wgsl << "@group(0) @binding(" << (3 + wi) << ") var<storage, read> w" << wi << ": array<f32>;\n";
        }
        wgsl << "\n@compute @workgroup_size(256)\n"
             << "fn main(@builtin(global_invocation_id) gid: vec3<u32>,\n"
             << "        @builtin(num_workgroups) num_wg: vec3<u32>) {\n"
             << "    let stride = num_wg.x * 256u;\n";
        if (need_col) {
            wgsl << "    let cols = max(1u, params.cols);\n";
        }
        wgsl << "    var i = gid.x;\n"
             << "    while (i < params.n) {\n";
        if (need_col) {
            wgsl << "        let c = i % cols;\n";
        }
        wgsl << "        var v: f32 = x[i];\n"
             << body.str()
             << "        y[i] = v;\n"
             << "        i = i + stride;\n"
             << "    }\n"
             << "}\n";

        const std::string wgsl_src = wgsl.str();
        PipelineHandle ph = hal.get_or_create_pipeline(key, wgsl_src.c_str(), "main");
        std::vector<BufferHandle> bufs;
        bufs.reserve(2 + weight_bufs.size());
        bufs.push_back(x.buf);
        bufs.push_back(y.buf);
        for (const auto& wb : weight_bufs) bufs.push_back(wb);
        hal.dispatch(ph, bufs, &params, sizeof(params), grid_1d_256(params.n));
        c.slots[last.out] = y;
    }

    static bool weights_same_format(const GpuWeight& a, const GpuWeight& b) noexcept {
        return a.dtype == b.dtype &&
               a.is_split_quant == b.is_split_quant &&
               a.is_mlx_affine == b.is_mlx_affine &&
               a.mlx_bits == b.mlx_bits &&
               a.mlx_group_size == b.mlx_group_size &&
               a.mlx_scale_is_bf16 == b.mlx_scale_is_bf16 &&
               a.row_scale_u32 == b.row_scale_u32;
    }

    bool exec_fused_residual_norm(const CompiledIR& compiled, const FusedExecStep& step, ExecCtx& c) {
        const auto& r  = compiled.ir.ops[static_cast<size_t>(step.op_begin)];
        const auto& rn = compiled.ir.ops[static_cast<size_t>(step.op_begin + 1)];
        if (r.in0.empty() || r.in1.empty() || !c.slots.count(r.in0) || !c.slots.count(r.in1)) return false;
        const auto& a = c.slots.at(r.in0);
        const auto& b = c.slots.at(r.in1);
        if (a.rows != b.rows || a.cols != b.cols || a.rows <= 0 || a.cols <= 0) return false;
        const GpuWeight* w = rn.weight.empty() ? nullptr : find_weight(rn.weight);
        if (w && w->cols != a.cols) return false;
        if (rn.attr.head_dim > 0 && rn.attr.head_dim != a.cols) return false;

        const float eps = (rn.attr.eps > 0.0f) ? rn.attr.eps : cfg.get_float("rms_eps", 1e-6f);
        GpuTensor out_res  = alloc_tensor(a.cols, a.rows);
        GpuTensor out_norm = alloc_tensor(a.cols, a.rows);
        FusedResidualRmsParams p{
            static_cast<uint32_t>(a.rows),
            static_cast<uint32_t>(a.cols),
            w ? 1u : 0u,
            rn.attr.add_one_weight ? 1u : 0u,
            eps, 0u, 0u, 0u
        };
        hal.dispatch(pipe("fused_residual_rmsnorm", wgpu_shaders::kFusedResidualRmsNorm),
                     {a.buf, b.buf, w ? w->buf : hal.dummy_buffer(), out_res.buf, out_norm.buf},
                     &p, sizeof(p), static_cast<uint32_t>(a.rows), 1u, 1u);
        c.slots[r.out]  = out_res;
        c.slots[rn.out] = out_norm;
        return true;
    }

    bool exec_fused_rope_cache(const CompiledIR& compiled, const FusedExecStep& step, ExecCtx& c) {
        if (c.is_training || c.ragged_env != nullptr) return false;
        const auto& r  = compiled.ir.ops[static_cast<size_t>(step.op_begin)];
        const auto& ca = compiled.ir.ops[static_cast<size_t>(step.op_begin + 1)];
        if (r.attr.rope_2d || !c.slots.count(r.in0)) return false;
        auto bit = caches.find(ca.weight);
        if (bit == caches.end()) return false;

        const auto& x = c.slots.at(r.in0);
        const OpShapeInfo* sh = (static_cast<size_t>(step.op_begin) < compiled.op_shapes.size())
                                    ? &compiled.op_shapes[static_cast<size_t>(step.op_begin)] : nullptr;
        const int hd = (sh && sh->head_dim > 0) ? sh->head_dim
                     : ((r.attr.head_dim > 0) ? r.attr.head_dim : cfg.get_int("head_dim", 64));
        if (hd <= 0 || (x.cols % hd) != 0) return false;
        const int nh        = x.cols / hd;
        const int rope_dims = std::max(2, static_cast<int>(std::lround(static_cast<float>(hd) * r.attr.rope_rotary)));
        auto& bank          = bit->second;
        if (bank.spec.feature_dim != x.cols) return false;
        if (bank.is_f16) {
            if ((hd & 3) != 0 || (rope_dims & 3) != 0) return false;
        } else {
            if ((hd & 1) != 0 || (rope_dims & 1) != 0) return false;
        }

        const float rbase       = (sh && sh->rope_base > 0.0f) ? sh->rope_base : cfg.get_float("rope_base", 10000.0f);
        const float fscale      = cfg.get_float("rope_freq_scale", 1.0f);
        const GpuWeight* freqs  = r.weight.empty() ? nullptr : find_weight(r.weight);
        const size_t l          = static_cast<size_t>(bank.spec.per_layer ? std::max(0, ca.layer_idx) : 0);
        const bool is_ring      = (ca.op == OpType::CACHE_RING);
        const int rlen          = is_ring ? ((ca.attr.ring_len > 0) ? ca.attr.ring_len : bank.spec.length) : 0;

        RopeCacheParams p{
            static_cast<uint32_t>(x.rows),
            static_cast<uint32_t>(nh),
            static_cast<uint32_t>(hd),
            static_cast<uint32_t>(rope_dims),
            static_cast<uint32_t>(std::max(0, c.n_past)),
            r.attr.rope_interleaved ? 1u : 0u,
            freqs ? 1u : 0u,
            freqs ? static_cast<uint32_t>(freqs->numel) : 0u,
            rbase,
            fscale,
            static_cast<uint32_t>(bank.spec.length),
            is_ring ? 1u : 0u,
            static_cast<uint32_t>(rlen),
            0u, 0u, 0u
        };
        BufferHandle fbuf = freqs ? freqs->buf : hal.dummy_buffer();
        if (bank.is_f16) {
            const uint32_t total = static_cast<uint32_t>(x.rows * nh * (hd / 4));
            hal.dispatch(pipe("rope_cache_f16", wgpu_shaders::kRopeCacheF16),
                         {x.buf, fbuf, bank.layers[l]}, &p, sizeof(p), grid_1d_256(total));
        } else {
            const uint32_t total = static_cast<uint32_t>(x.rows * nh * (hd / 2));
            hal.dispatch(pipe("rope_cache_f32", wgpu_shaders::kRopeCacheF32),
                         {x.buf, fbuf, bank.layers[l]}, &p, sizeof(p), grid_1d_256(total));
        }

        const int total_len = is_ring ? (c.n_past + x.rows) : std::min(bank.spec.length, c.n_past + x.rows);
        bank.filled[l]      = is_ring ? std::min(rlen, total_len) : total_len;
        c.slots[ca.out]     = GpuTensor{bank.spec.feature_dim, total_len, bank.layers[l], true, rlen, bank.is_f16};
        return true;
    }

    bool exec_fused_linear_residual(const CompiledIR& compiled, const FusedExecStep& step, ExecCtx& c) {
        const auto& lin = compiled.ir.ops[static_cast<size_t>(step.op_begin)];
        const auto& add = compiled.ir.ops[static_cast<size_t>(step.op_begin + 1)];
        const std::string& res_slot = (add.in0 == lin.out) ? add.in1 : add.in0;
        if (res_slot.empty() || !c.slots.count(lin.in0) || !c.slots.count(res_slot)) return false;
        const auto& x   = c.slots.at(lin.in0);
        const auto& res = c.slots.at(res_slot);
        const GpuWeight* w = find_weight(lin.weight);
        if (!w || res.rows != x.rows || res.cols != w->rows) return false;
        const GpuWeight* b = (!lin.bias.empty()) ? find_weight(lin.bias) : nullptr;
        GpuTensor y = alloc_tensor(w->rows, x.rows);
        dispatch_linear_ex(*w, x.buf, b ? b->buf : BufferHandle{}, res.buf, y.buf,
                           static_cast<uint32_t>(x.rows), static_cast<uint32_t>(w->rows),
                           static_cast<uint32_t>(w->cols), b != nullptr, true);
        c.slots[add.out] = y;
        return true;
    }

    bool exec_fused_gate_up(const CompiledIR& compiled, const FusedExecStep& step, ExecCtx& c) {
        const int g_idx = (step.gate_op_idx >= step.op_begin && step.gate_op_idx < step.op_end)
                              ? step.gate_op_idx : step.op_begin;
        const int u_idx = (step.up_op_idx >= step.op_begin && step.up_op_idx < step.op_end)
                              ? step.up_op_idx : (step.op_begin + 1);
        const auto& gate_nd = compiled.ir.ops[static_cast<size_t>(g_idx)];
        const auto& up_nd   = compiled.ir.ops[static_cast<size_t>(u_idx)];
        const auto& act_nd  = compiled.ir.ops[static_cast<size_t>(step.op_begin + 2)];
        if (!gate_nd.bias.empty() || !up_nd.bias.empty()) return false;
        if (!c.slots.count(gate_nd.in0)) return false;

        const auto& x       = c.slots.at(gate_nd.in0);
        const GpuWeight* wg = find_weight(gate_nd.weight);
        const GpuWeight* wu = find_weight(up_nd.weight);
        if (!wg || !wu || wg->rows != wu->rows || wg->cols != wu->cols) return false;
        if (!wg->shards.empty() || !wu->shards.empty()) return false;
        if (!weights_same_format(*wg, *wu)) return false;

        const uint32_t M        = static_cast<uint32_t>(x.rows);
        const uint32_t N        = static_cast<uint32_t>(wg->rows);
        const uint32_t K        = static_cast<uint32_t>(wg->cols);
        const uint32_t act_mode = (step.kind == FusedStepKind::FusedGateUpSwiGLU) ? 0u : 1u;
        // 编译期选择：wgpu.gemv -> 融合 GEMV；wgpu.tile32x64 -> 32x32 融合 GEMM；wgpu.tile64x64 -> 64x32 融合 GEMM（若该格式支持）
        const WgpuLinTier gu_tier  = active_linear_tier(M);
        const bool        use_gemv = tier_use_gemv(gu_tier, M, N);
        const bool        gu_64x32 = (gu_tier == WgpuLinTier::Auto) ? (M >= 32u) : (gu_tier == WgpuLinTier::Tile64);

        auto dispatch_gu = [&](PipelineHandle ph_gemv, PipelineHandle ph_gemm,
                               const std::vector<BufferHandle>& bufs,
                               uint32_t extra0, uint32_t extra1, bool allow_gemm,
                               bool force_gemm = false) -> bool {
            if ((!use_gemv || force_gemm) && M >= 4u && allow_gemm) {
                GateUpParams p{M, N, K, act_mode, 0u, extra0, extra1, 0u};
                hal.dispatch(ph_gemm, bufs, &p, sizeof(p),
                             div_ceil_u32(N, 32u), div_ceil_u32(M, 32u), 1u);
            } else {
                const uint32_t n_wg = div_ceil_u32(N, 4u);
                const uint32_t gx   = std::min<uint32_t>(n_wg, 32768u);
                const uint32_t gy   = div_ceil_u32(n_wg, gx);
                GateUpParams p{M, N, K, act_mode, gx, extra0, extra1, 0u};
                hal.dispatch(ph_gemv, bufs, &p, sizeof(p), gx, gy, M);
            }
            return true;
        };

        GpuTensor y = alloc_tensor(static_cast<int>(N), static_cast<int>(M));

        if (wg->is_mlx_affine) {
            const uint32_t extra0 = static_cast<uint32_t>(wg->mlx_group_size);
            const uint32_t extra1 = (wg->row_scale_u32 << 1u) | (wg->mlx_scale_is_bf16 ? 1u : 0u);
            if (wg->mlx_bits == 8 && (K & 15u) == 0u) {
                if (gu_64x32) {
                    GateUpParams p{M, N, K, act_mode, 0u, extra0, extra1, 0u};
                    hal.dispatch(pipe("fused_gu_gemm64x32_mlx8", wgpu_shaders::kFusedGateUpGemm64x32Mlx8),
                                 {x.buf, wg->buf, wg->scales_buf, wg->biases_buf,
                                  wu->buf, wu->scales_buf, wu->biases_buf, y.buf},
                                 &p, sizeof(p), div_ceil_u32(N, 32u), div_ceil_u32(M, 64u), 1u);
                } else {
                    dispatch_gu(pipe("fused_gu_gemv_mlx8", wgpu_shaders::kFusedGateUpGemvMlx8),
                                pipe("fused_gu_gemm_mlx8", wgpu_shaders::kFusedGateUpGemmMlx8),
                                {x.buf, wg->buf, wg->scales_buf, wg->biases_buf,
                                 wu->buf, wu->scales_buf, wu->biases_buf, y.buf},
                                extra0, extra1, (K & 31u) == 0u);
                }
                c.slots[act_nd.out] = y;
                return true;
            }
            if (wg->mlx_bits == 4 && (K & 31u) == 0u) {
                if (gu_64x32) {
                    GateUpParams p{M, N, K, act_mode, 0u, extra0, extra1, 0u};
                    hal.dispatch(pipe("fused_gu_gemm64x32_mlx4", wgpu_shaders::kFusedGateUpGemm64x32Mlx4),
                                 {x.buf, wg->buf, wg->scales_buf, wg->biases_buf,
                                  wu->buf, wu->scales_buf, wu->biases_buf, y.buf},
                                 &p, sizeof(p), div_ceil_u32(N, 32u), div_ceil_u32(M, 64u), 1u);
                } else {
                    dispatch_gu(pipe("fused_gu_gemv_mlx4", wgpu_shaders::kFusedGateUpGemvMlx4),
                                pipe("fused_gu_gemm_mlx4", wgpu_shaders::kFusedGateUpGemmMlx4),
                                {x.buf, wg->buf, wg->scales_buf, wg->biases_buf,
                                 wu->buf, wu->scales_buf, wu->biases_buf, y.buf},
                                extra0, extra1, true);
                }
                c.slots[act_nd.out] = y;
                return true;
            }
            return false;
        }
        if (wg->dtype == DType::F32 && (M >= 4u || (K & 3u) == 0u)) {
            dispatch_gu(pipe("fused_gu_gemv_f32", wgpu_shaders::kFusedGateUpGemvF32),
                        pipe("fused_gu_gemm_f32", wgpu_shaders::kFusedGateUpGemmF32),
                        {x.buf, wg->buf, wu->buf, y.buf}, 0u, 0u, true, (K & 3u) != 0u);
            c.slots[act_nd.out] = y;
            return true;
        }
        if (wg->dtype == DType::F16 && (K & 7u) == 0u) {
            dispatch_gu(pipe("fused_gu_gemv_f16", wgpu_shaders::kFusedGateUpGemvF16),
                        pipe("fused_gu_gemm_f16", wgpu_shaders::kFusedGateUpGemmF16),
                        {x.buf, wg->buf, wu->buf, y.buf}, 0u, 0u, true);
            c.slots[act_nd.out] = y;
            return true;
        }
        if (wg->dtype == DType::BF16 && (K & 7u) == 0u) {
            dispatch_gu(pipe("fused_gu_gemv_bf16", wgpu_shaders::kFusedGateUpGemvBF16),
                        pipe("fused_gu_gemm_bf16", wgpu_shaders::kFusedGateUpGemmBF16),
                        {x.buf, wg->buf, wu->buf, y.buf}, 0u, 0u, true);
            c.slots[act_nd.out] = y;
            return true;
        }
        if (wg->dtype == DType::Q8_0 && wg->is_split_quant && (K & 31u) == 0u) {
            if (gu_64x32) {
                GateUpParams p{M, N, K, act_mode, 0u, wg->row_scale_u32, 0u, 0u};
                hal.dispatch(pipe("fused_gu_gemm64x32_q8_0", wgpu_shaders::kFusedGateUpGemm64x32Q8_0),
                             {x.buf, wg->buf, wg->scales_buf, wu->buf, wu->scales_buf, y.buf},
                             &p, sizeof(p), div_ceil_u32(N, 32u), div_ceil_u32(M, 64u), 1u);
            } else {
                dispatch_gu(pipe("fused_gu_gemv_q8_0", wgpu_shaders::kFusedGateUpGemvQ8_0),
                            pipe("fused_gu_gemm_q8_0", wgpu_shaders::kFusedGateUpGemmQ8_0),
                            {x.buf, wg->buf, wg->scales_buf, wu->buf, wu->scales_buf, y.buf},
                            wg->row_scale_u32, 0u, true);
            }
            c.slots[act_nd.out] = y;
            return true;
        }
        if (wg->dtype == DType::Q4_0 && wg->is_split_quant && (K & 31u) == 0u) {
            dispatch_gu(pipe("fused_gu_gemv_q4_0", wgpu_shaders::kFusedGateUpGemvQ4_0),
                        pipe("fused_gu_gemm_q4_0", wgpu_shaders::kFusedGateUpGemmQ4_0),
                        {x.buf, wg->buf, wg->scales_buf, wu->buf, wu->scales_buf, y.buf},
                        wg->row_scale_u32, 0u, true);
            c.slots[act_nd.out] = y;
            return true;
        }
        if (wg->dtype == DType::Q5_0 && wg->is_split_quant && (K & 31u) == 0u) {
            dispatch_gu(pipe("fused_gu_gemv_q5_0", wgpu_shaders::kFusedGateUpGemvQ5_0),
                        pipe("fused_gu_gemm_q5_0", wgpu_shaders::kFusedGateUpGemmQ5_0),
                        {x.buf, wg->buf, wg->scales_buf, wu->buf, wu->scales_buf, y.buf},
                        wg->row_scale_u32, 0u, true);
            c.slots[act_nd.out] = y;
            return true;
        }
        if (wg->dtype == DType::Q4_K && (K & 255u) == 0u) {
            dispatch_gu(pipe("fused_gu_gemv_q4_k", wgpu_shaders::kFusedGateUpGemvQ4_K),
                        pipe("fused_gu_gemm_q4_k", wgpu_shaders::kFusedGateUpGemmQ4_K),
                        {x.buf, wg->buf, wu->buf, y.buf}, 0u, 0u, true);
            c.slots[act_nd.out] = y;
            return true;
        }
        if (wg->dtype == DType::Q5_K && (K & 255u) == 0u) {
            dispatch_gu(pipe("fused_gu_gemv_q5_k", wgpu_shaders::kFusedGateUpGemvQ5_K),
                        pipe("fused_gu_gemm_q5_k", wgpu_shaders::kFusedGateUpGemmQ5_K),
                        {x.buf, wg->buf, wu->buf, y.buf}, 0u, 0u, true);
            c.slots[act_nd.out] = y;
            return true;
        }
        if (wg->dtype == DType::Q6_K && wg->is_split_quant && (K & 255u) == 0u) {
            dispatch_gu(pipe("fused_gu_gemv_q6_k", wgpu_shaders::kFusedGateUpGemvQ6_K),
                        pipe("fused_gu_gemm_q6_k", wgpu_shaders::kFusedGateUpGemmQ6_K),
                        {x.buf, wg->buf, wg->scales_buf, wu->buf, wu->scales_buf, y.buf},
                        wg->row_scale_u32, 0u, true);
            c.slots[act_nd.out] = y;
            return true;
        }
        if (wg->dtype == DType::Q2_K && wg->is_split_quant && (K & 255u) == 0u) {
            dispatch_gu(pipe("fused_gu_gemv_q2_k", wgpu_shaders::kFusedGateUpGemvQ2_K),
                        pipe("fused_gu_gemm_q2_k", wgpu_shaders::kFusedGateUpGemmQ2_K),
                        {x.buf, wg->buf, wg->scales_buf, wu->buf, wu->scales_buf, y.buf},
                        wg->row_scale_u32, 0u, true);
            c.slots[act_nd.out] = y;
            return true;
        }
        if (wg->dtype == DType::Q3_K && wg->is_split_quant && (K & 255u) == 0u) {
            dispatch_gu(pipe("fused_gu_gemv_q3_k", wgpu_shaders::kFusedGateUpGemvQ3_K),
                        pipe("fused_gu_gemm_q3_k", wgpu_shaders::kFusedGateUpGemmQ3_K),
                        {x.buf, wg->buf, wg->scales_buf, wu->buf, wu->scales_buf, y.buf},
                        wg->row_scale_u32, 0u, true);
            c.slots[act_nd.out] = y;
            return true;
        }
        if (wg->dtype == DType::IQ4_NL && wg->is_split_quant && (K & 31u) == 0u) {
            dispatch_gu(pipe("fused_gu_gemv_iq4_nl", wgpu_shaders::kFusedGateUpGemvIQ4_NL),
                        pipe("fused_gu_gemm_iq4_nl", wgpu_shaders::kFusedGateUpGemmIQ4_NL),
                        {x.buf, wg->buf, wg->scales_buf, wu->buf, wu->scales_buf, y.buf},
                        wg->row_scale_u32, 0u, true);
            c.slots[act_nd.out] = y;
            return true;
        }
        if (wg->dtype == DType::IQ4_XS && wg->is_split_quant && (K & 255u) == 0u) {
            dispatch_gu(pipe("fused_gu_gemv_iq4_xs", wgpu_shaders::kFusedGateUpGemvIQ4_XS),
                        pipe("fused_gu_gemm_iq4_xs", wgpu_shaders::kFusedGateUpGemmIQ4_XS),
                        {x.buf, wg->buf, wg->scales_buf, wu->buf, wu->scales_buf, y.buf},
                        wg->row_scale_u32, 0u, true);
            c.slots[act_nd.out] = y;
            return true;
        }
        return false;
    }

    const FusedQkvEntry* get_or_build_fused_qkv(const OpNode& nq, const OpNode& nk, const OpNode& nv) {
        const GpuWeight* wq = find_weight(nq.weight);
        const GpuWeight* wk = find_weight(nk.weight);
        const GpuWeight* wv = find_weight(nv.weight);
        if (!wq || !wk || !wv) return nullptr;
        if (!wq->shards.empty() || !wk->shards.empty() || !wv->shards.empty()) return nullptr;
        if (wq->cols != wk->cols || wq->cols != wv->cols) return nullptr;
        if (!weights_same_format(*wq, *wk) || !weights_same_format(*wq, *wv)) return nullptr;
        if ((wq->qs_bytes & 3u) != 0u || (wk->qs_bytes & 3u) != 0u || (wv->qs_bytes & 3u) != 0u) return nullptr;

        const std::string key = nq.weight + "|" + nk.weight + "|" + nv.weight + "|" +
                                nq.bias + "|" + nk.bias + "|" + nv.bias;
        if (auto it = fused_qkv_cache.find(key); it != fused_qkv_cache.end()) {
            return &it->second;
        }

        const size_t tot_qs = wq->qs_bytes + wk->qs_bytes + wv->qs_bytes;
        const size_t max_sb = std::min<size_t>(hal.limits().max_storage_buffer_binding_size,
                                               effective_max_shard_bytes());
        constexpr size_t kMaxFusedQkvBudget = 1536ULL * 1024ULL * 1024ULL; // 1.5 GiB cap
        if (tot_qs == 0 || tot_qs > max_sb || fused_qkv_bytes + tot_qs > kMaxFusedQkvBudget) {
            return nullptr;
        }

        FusedQkvEntry ent;
        ent.Nq = static_cast<uint32_t>(wq->rows);
        ent.Nk = static_cast<uint32_t>(wk->rows);
        ent.Nv = static_cast<uint32_t>(wv->rows);
        ent.w  = *wq;
        ent.w.name      = key;
        ent.w.rows      = static_cast<int>(ent.Nq + ent.Nk + ent.Nv);
        ent.w.numel     = static_cast<size_t>(ent.w.rows) * static_cast<size_t>(ent.w.cols);
        ent.w.qs_bytes  = tot_qs;
        ent.w.raw_bytes = wq->raw_bytes + wk->raw_bytes + wv->raw_bytes;
        ent.w.buf       = hal.create_buffer(align_up_16(tot_qs), wgpu_hal::BUF_DEFAULT, "llmoo_qkv_qs");
        if (!ent.w.buf.valid()) return nullptr;
        hal.copy_buffer(wq->buf, 0, ent.w.buf, 0, wq->qs_bytes);
        hal.copy_buffer(wk->buf, 0, ent.w.buf, wq->qs_bytes, wk->qs_bytes);
        hal.copy_buffer(wv->buf, 0, ent.w.buf, wq->qs_bytes + wk->qs_bytes, wv->qs_bytes);

        size_t added_bytes = align_up_16(tot_qs);
        if (wq->scales_buf.valid()) {
            const size_t row_sc_bytes = static_cast<size_t>(wq->row_scale_u32) * sizeof(uint32_t);
            const size_t sq_b = static_cast<size_t>(ent.Nq) * row_sc_bytes;
            const size_t sk_b = static_cast<size_t>(ent.Nk) * row_sc_bytes;
            const size_t sv_b = static_cast<size_t>(ent.Nv) * row_sc_bytes;
            const size_t stot = sq_b + sk_b + sv_b;
            ent.w.scales_buf = hal.create_buffer(align_up_16(stot), wgpu_hal::BUF_DEFAULT, "llmoo_qkv_sc");
            if (!ent.w.scales_buf.valid()) {
                hal.destroy_buffer(ent.w.buf);
                return nullptr;
            }
            hal.copy_buffer(wq->scales_buf, 0, ent.w.scales_buf, 0, sq_b);
            hal.copy_buffer(wk->scales_buf, 0, ent.w.scales_buf, sq_b, sk_b);
            hal.copy_buffer(wv->scales_buf, 0, ent.w.scales_buf, sq_b + sk_b, sv_b);
            added_bytes += align_up_16(stot);

            if (wq->biases_buf.valid()) {
                ent.w.biases_buf = hal.create_buffer(align_up_16(stot), wgpu_hal::BUF_DEFAULT, "llmoo_qkv_bi");
                if (!ent.w.biases_buf.valid()) {
                    hal.destroy_buffer(ent.w.buf);
                    hal.destroy_buffer(ent.w.scales_buf);
                    return nullptr;
                }
                hal.copy_buffer(wq->biases_buf, 0, ent.w.biases_buf, 0, sq_b);
                hal.copy_buffer(wk->biases_buf, 0, ent.w.biases_buf, sq_b, sk_b);
                hal.copy_buffer(wv->biases_buf, 0, ent.w.biases_buf, sq_b + sk_b, sv_b);
                added_bytes += align_up_16(stot);
            }
        }

        const GpuWeight* bq = nq.bias.empty() ? nullptr : find_weight(nq.bias);
        const GpuWeight* bk = nk.bias.empty() ? nullptr : find_weight(nk.bias);
        const GpuWeight* bv = nv.bias.empty() ? nullptr : find_weight(nv.bias);
        if (bq || bk || bv) {
            const size_t btot = static_cast<size_t>(ent.Nq + ent.Nk + ent.Nv) * sizeof(float);
            ent.bias_buf = hal.create_buffer(align_up_16(btot), wgpu_hal::BUF_DEFAULT, "llmoo_qkv_bias");
            if (!ent.bias_buf.valid()) {
                hal.destroy_buffer(ent.w.buf);
                hal.destroy_buffer(ent.w.scales_buf);
                hal.destroy_buffer(ent.w.biases_buf);
                return nullptr;
            }
            hal.clear_buffer(ent.bias_buf, 0, align_up_16(btot));
            if (bq) hal.copy_buffer(bq->buf, 0, ent.bias_buf, 0, static_cast<size_t>(ent.Nq) * sizeof(float));
            if (bk) hal.copy_buffer(bk->buf, 0, ent.bias_buf, static_cast<size_t>(ent.Nq) * sizeof(float), static_cast<size_t>(ent.Nk) * sizeof(float));
            if (bv) hal.copy_buffer(bv->buf, 0, ent.bias_buf, static_cast<size_t>(ent.Nq + ent.Nk) * sizeof(float), static_cast<size_t>(ent.Nv) * sizeof(float));
            ent.has_bias = true;
            added_bytes += align_up_16(btot);
        }

        fused_qkv_bytes += added_bytes;
        auto [ins, _] = fused_qkv_cache.emplace(key, std::move(ent));
        return &ins->second;
    }

    bool exec_fused_qkv(const CompiledIR& compiled, const FusedExecStep& step, ExecCtx& c) {
        const auto& nq = compiled.ir.ops[static_cast<size_t>(step.op_begin)];
        const auto& nk = compiled.ir.ops[static_cast<size_t>(step.op_begin + 1)];
        const auto& nv = compiled.ir.ops[static_cast<size_t>(step.op_begin + 2)];
        if (!c.slots.count(nq.in0)) return false;

        const FusedQkvEntry* fq = get_or_build_fused_qkv(nq, nk, nv);
        if (!fq) return false;

        const auto& x    = c.slots.at(nq.in0);
        const uint32_t M = static_cast<uint32_t>(x.rows);
        const uint32_t K = static_cast<uint32_t>(fq->w.cols);
        const uint32_t Ntot = fq->Nq + fq->Nk + fq->Nv;

        GpuTensor yq = alloc_tensor(static_cast<int>(fq->Nq), static_cast<int>(M));
        GpuTensor yk = alloc_tensor(static_cast<int>(fq->Nk), static_cast<int>(M));
        GpuTensor yv = alloc_tensor(static_cast<int>(fq->Nv), static_cast<int>(M));

        // Direct 3-output decode / short-prefill GEMV (1 dispatch, 0 split pass!) for Q8_0 / Q5_0 / MLX8 / MLX4
        // （编译期选择 wgpu.gemv / wgpu.tile* 时以选择为准；否则使用默认启发式）
        if (tier_use_gemv(active_linear_tier(M), M, Ntot)) {
            BufferHandle bbuf = fq->has_bias ? fq->bias_buf : hal.dummy_buffer();
            const uint32_t n_wg = div_ceil_u32(Ntot, 8u);
            const uint32_t gx   = std::min<uint32_t>(n_wg, 32768u);
            const uint32_t gy   = div_ceil_u32(n_wg, gx);
            if (fq->w.is_mlx_affine && fq->w.mlx_bits == 8 && (K & 15u) == 0u) {
                const uint32_t extra0 = static_cast<uint32_t>(fq->w.mlx_group_size);
                const uint32_t extra1 = (fq->w.row_scale_u32 << 1u) | (fq->w.mlx_scale_is_bf16 ? 1u : 0u);
                QkvParams p{M, fq->Nq, fq->Nk, fq->Nv, K, fq->has_bias ? 1u : 0u, gx, extra0, extra1, 0u, 0u, 0u};
                hal.dispatch(pipe("gemv_qkv_mlx8_vec4", wgpu_shaders::kGemvQkvMlx8Vec4),
                             {x.buf, fq->w.buf, fq->w.scales_buf, fq->w.biases_buf, bbuf, yq.buf, yk.buf, yv.buf},
                             &p, sizeof(p), gx, gy, M);
                c.slots[nq.out] = yq;
                c.slots[nk.out] = yk;
                c.slots[nv.out] = yv;
                return true;
            }
            if (fq->w.is_mlx_affine && fq->w.mlx_bits == 4 && (K & 31u) == 0u) {
                const uint32_t extra0 = static_cast<uint32_t>(fq->w.mlx_group_size);
                const uint32_t extra1 = (fq->w.row_scale_u32 << 1u) | (fq->w.mlx_scale_is_bf16 ? 1u : 0u);
                QkvParams p{M, fq->Nq, fq->Nk, fq->Nv, K, fq->has_bias ? 1u : 0u, gx, extra0, extra1, 0u, 0u, 0u};
                hal.dispatch(pipe("gemv_qkv_mlx4_vec4", wgpu_shaders::kGemvQkvMlx4Vec4),
                             {x.buf, fq->w.buf, fq->w.scales_buf, fq->w.biases_buf, bbuf, yq.buf, yk.buf, yv.buf},
                             &p, sizeof(p), gx, gy, M);
                c.slots[nq.out] = yq;
                c.slots[nk.out] = yk;
                c.slots[nv.out] = yv;
                return true;
            }
            if (!fq->w.is_mlx_affine && fq->w.dtype == DType::Q8_0 && fq->w.is_split_quant && (K & 31u) == 0u) {
                QkvParams p{M, fq->Nq, fq->Nk, fq->Nv, K, fq->has_bias ? 1u : 0u, gx, fq->w.row_scale_u32, 0u, 0u, 0u, 0u};
                hal.dispatch(pipe("gemv_qkv_q8_0_vec4", wgpu_shaders::kGemvQkvQ8_0Vec4),
                             {x.buf, fq->w.buf, fq->w.scales_buf, bbuf, yq.buf, yk.buf, yv.buf},
                             &p, sizeof(p), gx, gy, M);
                c.slots[nq.out] = yq;
                c.slots[nk.out] = yk;
                c.slots[nv.out] = yv;
                return true;
            }
            if (!fq->w.is_mlx_affine && fq->w.dtype == DType::Q5_0 && fq->w.is_split_quant && (K & 31u) == 0u) {
                QkvParams p{M, fq->Nq, fq->Nk, fq->Nv, K, fq->has_bias ? 1u : 0u, gx, fq->w.row_scale_u32, 0u, 0u, 0u, 0u};
                hal.dispatch(pipe("gemv_qkv_q5_0_vec4", wgpu_shaders::kGemvQkvQ5_0Vec4),
                             {x.buf, fq->w.buf, fq->w.scales_buf, bbuf, yq.buf, yk.buf, yv.buf},
                             &p, sizeof(p), gx, gy, M);
                c.slots[nq.out] = yq;
                c.slots[nk.out] = yk;
                c.slots[nv.out] = yv;
                return true;
            }
        }

        // Prefill (M >= 4) or other dtypes: 1 fused GEMM/GEMV + 1 lightweight kSplit3
        GpuTensor y_all = alloc_tensor(static_cast<int>(Ntot), static_cast<int>(M));
        dispatch_linear_ex(fq->w, x.buf, fq->bias_buf, BufferHandle{}, y_all.buf,
                           M, Ntot, K, fq->has_bias, false);
        Split3Params sp{M, fq->Nq, fq->Nk, fq->Nv, 0u, 0u, 0u, 0u};
        hal.dispatch(pipe("split3", wgpu_shaders::kSplit3),
                     {y_all.buf, yq.buf, yk.buf, yv.buf}, &sp, sizeof(sp),
                     grid_1d_256(M * Ntot));
        c.slots[nq.out] = yq;
        c.slots[nk.out] = yk;
        c.slots[nv.out] = yv;
        return true;
    }

    void execute_compiled_plan(const CompiledIR& compiled, ExecCtx& ctx, int slice_op = -1) {
        auto maybe_slice = [&](int op_i) {
            if (slice_op > 0 && op_i == slice_op) {
                for (const auto& sname : compiled.slice_live_slots) {
                    auto sit = ctx.slots.find(sname);
                    if (sit != ctx.slots.end() && !sit->second.is_cache && sit->second.rows > 1) {
                        const auto& src = sit->second;
                        GpuTensor last  = alloc_tensor(src.cols, 1);
                        const size_t row_bytes = static_cast<size_t>(src.cols) * sizeof(float);
                        const size_t src_off   = static_cast<size_t>(src.rows - 1) * row_bytes;
                        hal.copy_buffer(src.buf, src_off, last.buf, 0, row_bytes);
                        sit->second = last;
                    }
                }
                ctx.n_past   += std::max(0, ctx.n_tokens - 1);
                ctx.batch     = 1;
                ctx.n_tokens  = 1;
            }
        };

        if (compiled.exec_plan.empty()) {
            for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
                maybe_slice(static_cast<int>(i));
                ctx.op_idx = i;
                dispatch_op(*this, compiled.ir.ops[i], ctx);
            }
            return;
        }
        struct ActiveStepGuard {
            const FusedExecStep*& ref;
            ~ActiveStepGuard() { ref = nullptr; }
        } active_guard{active_step};
        for (const auto& step : compiled.exec_plan) {
            maybe_slice(step.op_begin);
            ctx.op_idx  = static_cast<size_t>(step.op_begin);
            active_step = step.kernel_choices.empty() ? nullptr : &step;
            if (step.kind == FusedStepKind::FusedElemChain) {
                exec_fused_elem_chain(compiled, step, ctx);
                continue;
            }
            if (step.kind == FusedStepKind::FusedMoeRouterTopK) {
                exec_fused_moe_router_topk(compiled, step, ctx);
                continue;
            }
            if (step.kind == FusedStepKind::FusedResidualNorm &&
                exec_fused_residual_norm(compiled, step, ctx)) {
                continue;
            }
            if (step.kind == FusedStepKind::FusedRopeCache &&
                exec_fused_rope_cache(compiled, step, ctx)) {
                continue;
            }
            if (step.kind == FusedStepKind::FusedLinearResidual &&
                exec_fused_linear_residual(compiled, step, ctx)) {
                continue;
            }
            if ((step.kind == FusedStepKind::FusedGateUpSwiGLU ||
                 step.kind == FusedStepKind::FusedGateUpGeGLU) &&
                exec_fused_gate_up(compiled, step, ctx)) {
                continue;
            }
            if (step.kind == FusedStepKind::FusedQKV &&
                exec_fused_qkv(compiled, step, ctx)) {
                continue;
            }
            for (int oi = step.op_begin; oi < step.op_end; ++oi) {
                ctx.op_idx = static_cast<size_t>(oi);
                dispatch_op(*this, compiled.ir.ops[static_cast<size_t>(oi)], ctx);
            }
        }
    }

    // ========================================================================
    // Full GPU Autograd Backward Pass + AdamW / SGD Optimizer Step
    // ========================================================================
    struct SavedOpInputs {
        GpuTensor in0;
        GpuTensor in1;
        GpuTensor in2;
        GpuTensor out;
    };

    bool run_backward_and_optimize(const CompiledIR&                 compiled,
                                   const std::vector<SavedOpInputs>& saved,
                                   const GpuTensor&                  d_logits_in,
                                   BufferHandle                      tokens_buf,
                                   int                               n_tokens,
                                   const TrainConfig&                train_cfg,
                                   float                             max_grad_norm) {
        std::unordered_map<std::string, GpuTensor> slot_grads;
        std::unordered_map<std::string, GpuTensor> weight_grads;

        auto clone_tensor = [&](const GpuTensor& t) -> GpuTensor {
            GpuTensor copy = alloc_tensor(t.cols, t.rows);
            hal.copy_buffer(t.buf, 0, copy.buf, 0, t.numel() * sizeof(float));
            return copy;
        };

        auto accum_slot_grad = [&](const std::string& sname, const GpuTensor& dg, bool can_steal) {
            if (sname.empty() || !dg.buf.valid()) return;
            auto it = slot_grads.find(sname);
            if (it == slot_grads.end()) {
                slot_grads[sname] = can_steal ? dg : clone_tensor(dg);
            } else {
                if (it->second.buf == dg.buf) {
                    GpuTensor sum = alloc_tensor(dg.cols, dg.rows);
                    dispatch_binary_2d(it->second.buf, static_cast<uint32_t>(dg.rows), static_cast<uint32_t>(dg.cols),
                                       dg.buf,         static_cast<uint32_t>(dg.rows), static_cast<uint32_t>(dg.cols),
                                       sum.buf,        static_cast<uint32_t>(dg.rows), static_cast<uint32_t>(dg.cols), 0u);
                    it->second = sum;
                } else {
                    dispatch_add_inplace(dg.buf, it->second.buf, static_cast<uint32_t>(dg.numel()), 1.0f);
                }
            }
        };

        auto get_or_alloc_wgrad = [&](const std::string& wname, const GpuWeight& w, bool& is_accum) -> GpuTensor& {
            auto it = weight_grads.find(wname);
            if (it != weight_grads.end()) {
                is_accum = true;
                return it->second;
            }
            is_accum = false;
            GpuTensor g = alloc_tensor(w.cols, w.rows);
            auto [ins, _] = weight_grads.emplace(wname, g);
            return ins->second;
        };

        slot_grads["logits"] = d_logits_in;

        auto dispatch_binary_bwd = [&](BufferHandle a_buf, uint32_t a_r, uint32_t a_c,
                                       BufferHandle b_buf, uint32_t b_r, uint32_t b_c,
                                       BufferHandle dy_buf, uint32_t out_r, uint32_t out_c,
                                       BufferHandle dst_buf, uint32_t dst_r, uint32_t dst_c,
                                       uint32_t op_code, bool target_is_b, bool accumulate) {
            BinaryBwdParams bp{
                out_r, out_c, a_r, a_c, b_r, b_c, dst_r, dst_c,
                op_code, target_is_b ? 1u : 0u, accumulate ? 1u : 0u, 0u
            };
            if (dst_r == 1u && dst_c == 1u) {
                hal.dispatch(pipe("binary_bwd_scalar", wgpu_shaders::kBinaryBwdScalar),
                             {a_buf, b_buf, dy_buf, dst_buf}, &bp, sizeof(bp), 1u, 1u, 1u);
            } else {
                hal.dispatch(pipe("binary_bwd_arg", wgpu_shaders::kBinaryBwdArg),
                             {a_buf, b_buf, dy_buf, dst_buf}, &bp, sizeof(bp),
                             grid_1d_256(dst_r * dst_c));
            }
        };

        auto resolve_spatial_dims = [](int rows, int attr_h, int attr_w, int& N, int& H_in, int& W_in) {
            H_in = attr_h;
            W_in = attr_w;
            if (H_in <= 0 && W_in <= 0) {
                H_in = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(rows)))));
                W_in = std::max(1, rows / H_in);
            } else if (H_in <= 0) {
                H_in = std::max(1, rows / W_in);
            } else if (W_in <= 0) {
                W_in = std::max(1, rows / H_in);
            }
            N = std::max(1, rows / std::max(1, H_in * W_in));
        };

        for (int i = static_cast<int>(compiled.ir.ops.size()) - 1; i >= 0; --i) {
            const OpNode&        node = compiled.ir.ops[static_cast<size_t>(i)];
            const SavedOpInputs& sv   = saved[static_cast<size_t>(i)];

            // Multi-output SLICE_QKV: gather active gradients across q/k/v
            if (node.op == OpType::SLICE_QKV) {
                const std::string k_slot = (node.extra_outs.size() >= 1) ? node.extra_outs[0] : std::string();
                const std::string v_slot = (node.extra_outs.size() >= 2) ? node.extra_outs[1] : std::string();
                const bool has_q = !node.out.empty() && slot_grads.count(node.out) > 0;
                const bool has_k = !k_slot.empty() && slot_grads.count(k_slot) > 0;
                const bool has_v = !v_slot.empty() && slot_grads.count(v_slot) > 0;
                if (!has_q && !has_k && !has_v) continue;

                const int rows = sv.in0.rows;
                const int d    = sv.in0.cols / 3;
                auto take_or_zero = [&](const std::string& s) -> GpuTensor {
                    if (!s.empty()) {
                        auto it = slot_grads.find(s);
                        if (it != slot_grads.end()) {
                            GpuTensor g = it->second;
                            slot_grads.erase(it);
                            return g;
                        }
                    }
                    GpuTensor z = alloc_tensor(d, rows);
                    hal.clear_buffer(z.buf, 0, z.numel() * sizeof(float));
                    return z;
                };
                GpuTensor dq = take_or_zero(node.out);
                GpuTensor dk = take_or_zero(k_slot);
                GpuTensor dv = take_or_zero(v_slot);

                GpuTensor dqk = alloc_tensor(2 * d, rows);
                ConcatParams cp1{static_cast<uint32_t>(rows), static_cast<uint32_t>(d), static_cast<uint32_t>(d), 0u};
                hal.dispatch(pipe("concat_last", wgpu_shaders::kConcatLast), {dq.buf, dk.buf, dqk.buf},
                             &cp1, sizeof(cp1), grid_1d_256(static_cast<uint32_t>(dqk.numel())));
                GpuTensor dx = alloc_tensor(3 * d, rows);
                ConcatParams cp2{static_cast<uint32_t>(rows), static_cast<uint32_t>(2 * d), static_cast<uint32_t>(d), 0u};
                hal.dispatch(pipe("concat_last", wgpu_shaders::kConcatLast), {dqk.buf, dv.buf, dx.buf},
                             &cp2, sizeof(cp2), grid_1d_256(static_cast<uint32_t>(dx.numel())));
                accum_slot_grad(node.in0, dx, true);
                continue;
            }

            auto git = slot_grads.find(node.out);
            if (git == slot_grads.end()) continue;
            GpuTensor dy = git->second;
            slot_grads.erase(git);

            switch (node.op) {
                case OpType::LINEAR: {
                    const GpuWeight* w = find_weight(node.weight);
                    if (!w || w->dtype != DType::F32) {
                        std::fprintf(stderr, "[llmoo/wgpu] Backward error: weight '%s' for LINEAR #%d is missing or non-F32\n",
                                     node.weight.c_str(), i);
                        return false;
                    }
                    const uint32_t M = static_cast<uint32_t>(sv.in0.rows);
                    const uint32_t N = static_cast<uint32_t>(w->rows);
                    const uint32_t K = static_cast<uint32_t>(w->cols);

                    if (!is_weight_frozen(w->name, train_cfg.frozen_weights)) {
                        bool acc = false;
                        auto& gw = get_or_alloc_wgrad(w->name, *w, acc);
                        BwdDwParams dp{M, N, K, acc ? 1u : 0u};
                        hal.dispatch(pipe("linear_bwd_dw", wgpu_shaders::kLinearBwdDw),
                                     {dy.buf, sv.in0.buf, gw.buf}, &dp, sizeof(dp),
                                     div_ceil_u32(K, 16u), div_ceil_u32(N, 16u), 1u);
                    }
                    if (!node.bias.empty()) {
                        const GpuWeight* b = find_weight(node.bias);
                        if (b && b->dtype == DType::F32 && !is_weight_frozen(b->name, train_cfg.frozen_weights)) {
                            bool acc = false;
                            auto& gb = get_or_alloc_wgrad(b->name, *b, acc);
                            BwdDbParams bp{M, N, acc ? 1u : 0u, 0u};
                            hal.dispatch(pipe("linear_bwd_dbias", wgpu_shaders::kLinearBwdDbias),
                                         {dy.buf, gb.buf}, &bp, sizeof(bp), N, 1u, 1u);
                        }
                    }
                    if (!node.in0.empty() && node.in0 != "inputs" && node.in0 != "tokens") {
                        GpuTensor dx = alloc_tensor(static_cast<int>(K), static_cast<int>(M));
                        // dX[M, K] = dY[M, N] @ W[N, K] (transpose_b = false!)
                        dispatch_matmul_f32(dy.buf, w->buf, BufferHandle{}, dx.buf, M, K, N, false, false);
                        accum_slot_grad(node.in0, dx, true);
                    }
                    break;
                }
                case OpType::MATMUL: {
                    const uint32_t M = static_cast<uint32_t>(sv.in0.rows);
                    const uint32_t K = static_cast<uint32_t>(sv.in0.cols);
                    const uint32_t N = static_cast<uint32_t>(node.attr.transpose_b ? sv.in1.rows : sv.in1.cols);
                    if (!node.in0.empty() && node.in0 != "inputs" && node.in0 != "tokens") {
                        GpuTensor da = alloc_tensor(static_cast<int>(K), static_cast<int>(M));
                        dispatch_matmul_f32(dy.buf, sv.in1.buf, BufferHandle{}, da.buf,
                                            M, K, N, false, !node.attr.transpose_b);
                        accum_slot_grad(node.in0, da, true);
                    }
                    if (!node.in1.empty() && node.in1 != "inputs" && node.in1 != "tokens") {
                        GpuTensor db = alloc_tensor(sv.in1.cols, sv.in1.rows);
                        if (node.attr.transpose_b) {
                            // dB[N, K] = dY[M, N]^T @ A[M, K]
                            BwdDwParams dp{M, N, K, 0u};
                            hal.dispatch(pipe("linear_bwd_dw", wgpu_shaders::kLinearBwdDw),
                                         {dy.buf, sv.in0.buf, db.buf}, &dp, sizeof(dp),
                                         div_ceil_u32(K, 16u), div_ceil_u32(N, 16u), 1u);
                        } else {
                            // dB[K, N] = A[M, K]^T @ dY[M, N]
                            BwdDwParams dp{M, K, N, 0u};
                            hal.dispatch(pipe("linear_bwd_dw", wgpu_shaders::kLinearBwdDw),
                                         {sv.in0.buf, dy.buf, db.buf}, &dp, sizeof(dp),
                                         div_ceil_u32(N, 16u), div_ceil_u32(K, 16u), 1u);
                        }
                        accum_slot_grad(node.in1, db, true);
                    }
                    break;
                }
                case OpType::RELU:
                case OpType::GELU:
                case OpType::SILU:
                case OpType::SIGMOID:
                case OpType::TANH:
                case OpType::LOGIT_SOFTCAP:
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
                case OpType::SOFTPLUS: {
                    uint32_t code = 0u;
                    float alpha = 0.0f;
                    float beta  = 0.0f;
                    switch (node.op) {
                        case OpType::RELU:          code = 0u; break;
                        case OpType::GELU:          code = 1u; break;
                        case OpType::SILU:          code = 2u; break;
                        case OpType::SIGMOID:       code = 3u; break;
                        case OpType::TANH:          code = 4u; break;
                        case OpType::LOGIT_SOFTCAP: code = 5u; alpha = (node.attr.softcap > 0.0f) ? node.attr.softcap : 30.0f; break;
                        case OpType::EXP:           code = 6u; break;
                        case OpType::LOG:           code = 7u; break;
                        case OpType::SQRT:          code = 8u; break;
                        case OpType::RSQRT:         code = 9u; break;
                        case OpType::SQR:           code = 10u; break;
                        case OpType::ABS:           code = 11u; break;
                        case OpType::NEG:           code = 12u; break;
                        case OpType::COS:           code = 13u; break;
                        case OpType::SIN:           code = 14u; break;
                        case OpType::CLAMP:         code = 15u; alpha = node.attr.clamp_min; beta = node.attr.clamp_max; break;
                        case OpType::SOFTPLUS:      code = 16u; break;
                        default: break;
                    }
                    GpuTensor dx = alloc_tensor(sv.in0.cols, sv.in0.rows);
                    ActBwdParams ap{static_cast<uint32_t>(sv.in0.numel()), code, alpha, beta};
                    hal.dispatch(pipe("act_bwd", wgpu_shaders::kActBwd), {sv.in0.buf, dy.buf, dx.buf},
                                 &ap, sizeof(ap), grid_1d_256(static_cast<uint32_t>(sv.in0.numel())));
                    accum_slot_grad(node.in0, dx, true);
                    break;
                }
                case OpType::ADD_SCALAR: {
                    accum_slot_grad(node.in0, dy, true);
                    break;
                }
                case OpType::SWIGLU:
                case OpType::GEGLU: {
                    GpuTensor dgate = alloc_tensor(sv.in0.cols, sv.in0.rows);
                    GpuTensor dup   = alloc_tensor(sv.in1.cols, sv.in1.rows);
                    GluBwdParams gp{static_cast<uint32_t>(sv.in0.numel()),
                                    (node.op == OpType::SWIGLU) ? 0u : 1u, 0u, 0u};
                    hal.dispatch(pipe("glu_bwd", wgpu_shaders::kGluBwd),
                                 {sv.in0.buf, sv.in1.buf, dy.buf, dgate.buf, dup.buf},
                                 &gp, sizeof(gp), grid_1d_256(static_cast<uint32_t>(sv.in0.numel())));
                    accum_slot_grad(node.in0, dgate, true);
                    accum_slot_grad(node.in1, dup, true);
                    break;
                }
                case OpType::RESIDUAL_ADD: {
                    accum_slot_grad(node.in0, dy, false);
                    accum_slot_grad(node.in1, dy, false);
                    break;
                }
                case OpType::EW_ADD:
                case OpType::EW_SUB:
                case OpType::EW_MUL:
                case OpType::EW_DIV:
                case OpType::EW_MINMAX: {
                    uint32_t op_code = 0u;
                    if (node.op == OpType::EW_ADD)         op_code = 0u;
                    else if (node.op == OpType::EW_SUB)    op_code = 1u;
                    else if (node.op == OpType::EW_MUL)    op_code = 2u;
                    else if (node.op == OpType::EW_DIV)    op_code = 3u;
                    else op_code = node.attr.is_min ? 7u : 6u;

                    BufferHandle b_buf{};
                    uint32_t b_rows = 1u, b_cols = 1u;
                    const GpuWeight* b_w = nullptr;
                    if (!node.in1.empty()) {
                        b_buf  = sv.in1.buf;
                        b_rows = static_cast<uint32_t>(sv.in1.rows);
                        b_cols = static_cast<uint32_t>(sv.in1.cols);
                    } else if (!node.weight.empty()) {
                        b_w = find_weight(node.weight);
                        if (!b_w || b_w->dtype != DType::F32) {
                            std::fprintf(stderr, "[llmoo/wgpu] Backward error: weight '%s' for %s #%d missing or non-F32\n",
                                         node.weight.c_str(), op_type_name(node.op), i);
                            return false;
                        }
                        b_buf  = b_w->buf;
                        b_rows = 1u;
                        b_cols = static_cast<uint32_t>(b_w->numel);
                    } else {
                        std::fprintf(stderr, "[llmoo/wgpu] Backward error: missing rhs for %s #%d\n",
                                     op_type_name(node.op), i);
                        return false;
                    }

                    const uint32_t a_rows = static_cast<uint32_t>(sv.in0.rows);
                    const uint32_t a_cols = static_cast<uint32_t>(sv.in0.cols);
                    const uint32_t out_r  = static_cast<uint32_t>(dy.rows);
                    const uint32_t out_c  = static_cast<uint32_t>(dy.cols);

                    if (!node.in0.empty() && node.in0 != "inputs" && node.in0 != "tokens") {
                        if (op_code == 0u && a_rows == out_r && a_cols == out_c) {
                            accum_slot_grad(node.in0, dy, false);
                        } else if (op_code == 1u && a_rows == out_r && a_cols == out_c) {
                            accum_slot_grad(node.in0, dy, false);
                        } else {
                            GpuTensor da = alloc_tensor(sv.in0.cols, sv.in0.rows);
                            dispatch_binary_bwd(sv.in0.buf, a_rows, a_cols, b_buf, b_rows, b_cols,
                                                dy.buf, out_r, out_c, da.buf, a_rows, a_cols,
                                                op_code, false, false);
                            accum_slot_grad(node.in0, da, true);
                        }
                    }

                    if (b_w) {
                        if (!is_weight_frozen(b_w->name, train_cfg.frozen_weights)) {
                            bool acc = false;
                            auto& gw = get_or_alloc_wgrad(b_w->name, *b_w, acc);
                            dispatch_binary_bwd(sv.in0.buf, a_rows, a_cols, b_buf, b_rows, b_cols,
                                                dy.buf, out_r, out_c, gw.buf, 1u, b_cols,
                                                op_code, true, acc);
                        }
                    } else if (!node.in1.empty() && node.in1 != "inputs" && node.in1 != "tokens") {
                        if (op_code == 0u && b_rows == out_r && b_cols == out_c) {
                            accum_slot_grad(node.in1, dy, false);
                        } else {
                            GpuTensor db = alloc_tensor(sv.in1.cols, sv.in1.rows);
                            dispatch_binary_bwd(sv.in0.buf, a_rows, a_cols, b_buf, b_rows, b_cols,
                                                dy.buf, out_r, out_c, db.buf, b_rows, b_cols,
                                                op_code, true, false);
                            accum_slot_grad(node.in1, db, true);
                        }
                    }
                    break;
                }
                case OpType::SCALE: {
                    const GpuWeight* w = node.weight.empty() ? nullptr : find_weight(node.weight);
                    if (w && w->dtype == DType::F32 && !is_weight_frozen(w->name, train_cfg.frozen_weights)) {
                        bool acc = false;
                        auto& gw = get_or_alloc_wgrad(w->name, *w, acc);
                        dispatch_binary_bwd(sv.in0.buf, static_cast<uint32_t>(sv.in0.rows), static_cast<uint32_t>(sv.in0.cols),
                                            w->buf, 1u, 1u,
                                            dy.buf, static_cast<uint32_t>(dy.rows), static_cast<uint32_t>(dy.cols),
                                            gw.buf, 1u, 1u, 2u, true, acc);
                    }
                    if (!node.in0.empty() && node.in0 != "inputs" && node.in0 != "tokens") {
                        GpuTensor dx = alloc_tensor(sv.in0.cols, sv.in0.rows);
                        dispatch_unary(dy.buf, dx.buf, static_cast<uint32_t>(dy.numel()), 11u,
                                       node.attr.scale, w ? w->buf : BufferHandle{});
                        accum_slot_grad(node.in0, dx, true);
                    }
                    break;
                }
                case OpType::RMS_NORM: {
                    const GpuWeight* w = node.weight.empty() ? nullptr : find_weight(node.weight);
                    const float eps    = (node.attr.eps > 0.0f) ? node.attr.eps : cfg.get_float("rms_eps", 1e-6f);
                    const int norm_d   = w ? w->cols : ((node.attr.head_dim > 0) ? node.attr.head_dim : sv.in0.cols);
                    const int n_grp    = (norm_d > 0 && (sv.in0.cols % norm_d) == 0) ? (sv.in0.cols / norm_d) : 1;
                    const int g_dim    = sv.in0.cols / n_grp;

                    if (w && w->dtype == DType::F32 && !is_weight_frozen(w->name, train_cfg.frozen_weights)) {
                        bool acc = false;
                        auto& gw = get_or_alloc_wgrad(w->name, *w, acc);
                        RmsBwdDwParams dwp{
                            static_cast<uint32_t>(sv.in0.rows),
                            static_cast<uint32_t>(sv.in0.cols),
                            static_cast<uint32_t>(g_dim),
                            acc ? 1u : 0u,
                            eps, 0u, 0u, 0u
                        };
                        hal.dispatch(pipe("rms_norm_bwd_dw", wgpu_shaders::kRmsNormBwdDw),
                                     {sv.in0.buf, dy.buf, gw.buf}, &dwp, sizeof(dwp),
                                     grid_1d_256(static_cast<uint32_t>(g_dim)));
                    }
                    if (!node.in0.empty() && node.in0 != "inputs" && node.in0 != "tokens") {
                        GpuTensor dx = alloc_tensor(sv.in0.cols, sv.in0.rows);
                        RmsNormParams rp{
                            static_cast<uint32_t>(sv.in0.rows),
                            static_cast<uint32_t>(sv.in0.cols),
                            static_cast<uint32_t>(g_dim),
                            w ? 1u : 0u,
                            node.attr.add_one_weight ? 1u : 0u,
                            eps, 0u, 0u
                        };
                        hal.dispatch(pipe("rms_norm_bwd_dx", wgpu_shaders::kRmsNormBwdDx),
                                     {sv.in0.buf, w ? w->buf : hal.dummy_buffer(), dy.buf, dx.buf},
                                     &rp, sizeof(rp),
                                     static_cast<uint32_t>(n_grp), static_cast<uint32_t>(sv.in0.rows), 1u);
                        accum_slot_grad(node.in0, dx, true);
                    }
                    break;
                }
                case OpType::LAYER_NORM: {
                    const GpuWeight* w = node.weight.empty() ? nullptr : find_weight(node.weight);
                    const GpuWeight* b = node.bias.empty() ? nullptr : find_weight(node.bias);
                    const float eps    = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
                    const bool train_w = w && w->dtype == DType::F32 && !is_weight_frozen(w->name, train_cfg.frozen_weights);
                    const bool train_b = b && b->dtype == DType::F32 && !is_weight_frozen(b->name, train_cfg.frozen_weights);
                    if (train_w || train_b) {
                        bool acc_w = false, acc_b = false;
                        BufferHandle gw_buf = train_w ? get_or_alloc_wgrad(w->name, *w, acc_w).buf : hal.dummy_buffer();
                        BufferHandle gb_buf = train_b ? get_or_alloc_wgrad(b->name, *b, acc_b).buf : hal.dummy_buffer();
                        LnBwdDwDbParams p{
                            static_cast<uint32_t>(sv.in0.rows),
                            static_cast<uint32_t>(sv.in0.cols),
                            train_w ? 1u : 0u,
                            train_b ? 1u : 0u,
                            acc_w ? 1u : 0u,
                            eps,
                            acc_b ? 1u : 0u,
                            0u
                        };
                        hal.dispatch(pipe("ln_bwd_dwdb", wgpu_shaders::kLayerNormBwdDwDb),
                                     {sv.in0.buf, dy.buf, gw_buf, gb_buf}, &p, sizeof(p),
                                     grid_1d_256(static_cast<uint32_t>(sv.in0.cols)));
                    }
                    if (!node.in0.empty() && node.in0 != "inputs" && node.in0 != "tokens") {
                        GpuTensor dx = alloc_tensor(sv.in0.cols, sv.in0.rows);
                        LnBwdDxParams dxp{
                            static_cast<uint32_t>(sv.in0.rows),
                            static_cast<uint32_t>(sv.in0.cols),
                            w ? 1u : 0u, 0u,
                            eps, 0u, 0u, 0u
                        };
                        hal.dispatch(pipe("ln_bwd_dx", wgpu_shaders::kLayerNormBwdDx),
                                     {sv.in0.buf, w ? w->buf : hal.dummy_buffer(), dy.buf, dx.buf},
                                     &dxp, sizeof(dxp), static_cast<uint32_t>(sv.in0.rows), 1u, 1u);
                        accum_slot_grad(node.in0, dx, true);
                    }
                    break;
                }
                case OpType::GROUP_NORM: {
                    const GpuWeight* w = node.weight.empty() ? nullptr : find_weight(node.weight);
                    const GpuWeight* b = node.bias.empty() ? nullptr : find_weight(node.bias);
                    const float eps    = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-5f;
                    const int C        = sv.in0.cols;
                    int G              = (node.attr.groups > 0) ? node.attr.groups : 32;
                    if (G > C || (C % G) != 0) {
                        G = std::min(G, C);
                        while (G > 1 && (C % G) != 0) --G;
                    }
                    int spatial = 1;
                    if (node.attr.in_h > 0 || node.attr.in_w > 0) {
                        const int H  = (node.attr.in_h > 0) ? node.attr.in_h : std::max(1, sv.in0.rows / node.attr.in_w);
                        const int W  = (node.attr.in_w > 0) ? node.attr.in_w : std::max(1, sv.in0.rows / node.attr.in_h);
                        const int sp = H * W;
                        if (sp > 0 && (sv.in0.rows % sp) == 0) spatial = sp;
                    }
                    const int N = std::max(1, sv.in0.rows / spatial);

                    GpuTensor dx    = alloc_tensor(C, sv.in0.rows);
                    GpuTensor stats = alloc_tensor(2, N * G);
                    GroupNormParams gnp{
                        static_cast<uint32_t>(N),
                        static_cast<uint32_t>(C),
                        static_cast<uint32_t>(spatial),
                        static_cast<uint32_t>(G),
                        w ? 1u : 0u,
                        b ? 1u : 0u,
                        eps, 0u
                    };
                    hal.dispatch(pipe("group_norm_bwd_dx", wgpu_shaders::kGroupNormBwdDx),
                                 {sv.in0.buf, w ? w->buf : hal.dummy_buffer(), dy.buf, dx.buf, stats.buf},
                                 &gnp, sizeof(gnp), static_cast<uint32_t>(G), static_cast<uint32_t>(N), 1u);

                    const bool train_w = w && w->dtype == DType::F32 && !is_weight_frozen(w->name, train_cfg.frozen_weights);
                    const bool train_b = b && b->dtype == DType::F32 && !is_weight_frozen(b->name, train_cfg.frozen_weights);
                    if (train_w || train_b) {
                        bool acc_w = false, acc_b = false;
                        BufferHandle gw_buf = train_w ? get_or_alloc_wgrad(w->name, *w, acc_w).buf : hal.dummy_buffer();
                        BufferHandle gb_buf = train_b ? get_or_alloc_wgrad(b->name, *b, acc_b).buf : hal.dummy_buffer();
                        GroupNormBwdDwDbParams dwp{
                            static_cast<uint32_t>(N),
                            static_cast<uint32_t>(C),
                            static_cast<uint32_t>(spatial),
                            static_cast<uint32_t>(G),
                            train_w ? 1u : 0u,
                            train_b ? 1u : 0u,
                            acc_w ? 1u : 0u,
                            acc_b ? 1u : 0u
                        };
                        hal.dispatch(pipe("group_norm_bwd_dwdb", wgpu_shaders::kGroupNormBwdDwDb),
                                     {sv.in0.buf, dy.buf, stats.buf, gw_buf, gb_buf},
                                     &dwp, sizeof(dwp), grid_1d_256(static_cast<uint32_t>(C)));
                    }
                    accum_slot_grad(node.in0, dx, true);
                    break;
                }
                case OpType::L2_NORM: {
                    const float eps = (node.attr.eps > 0.0f) ? node.attr.eps : 1e-6f;
                    GpuTensor dx = alloc_tensor(sv.in0.cols, sv.in0.rows);
                    L2NormParams p{static_cast<uint32_t>(sv.in0.rows), static_cast<uint32_t>(sv.in0.cols), eps, 0u};
                    hal.dispatch(pipe("l2_norm_bwd_dx", wgpu_shaders::kL2NormBwdDx),
                                 {sv.in0.buf, dy.buf, dx.buf}, &p, sizeof(p),
                                 static_cast<uint32_t>(sv.in0.rows), 1u, 1u);
                    accum_slot_grad(node.in0, dx, true);
                    break;
                }
                case OpType::REDUCE_MEAN:
                case OpType::REDUCE_SUM:
                case OpType::REDUCE_MAX:
                case OpType::MEAN_POOL: {
                    const bool axis0 = (node.op == OpType::MEAN_POOL) || (node.attr.axis == 0 || node.attr.axis == -2);
                    uint32_t mode = 0u;
                    if (node.op == OpType::REDUCE_SUM)      mode = 1u;
                    else if (node.op == OpType::REDUCE_MAX) mode = 2u;
                    GpuTensor dx = alloc_tensor(sv.in0.cols, sv.in0.rows);
                    ReduceParams rp{
                        static_cast<uint32_t>(sv.in0.rows),
                        static_cast<uint32_t>(sv.in0.cols),
                        mode,
                        axis0 ? 1u : 0u
                    };
                    hal.dispatch(pipe("reduce_bwd", wgpu_shaders::kReduceBwd),
                                 {sv.in0.buf, dy.buf, dx.buf}, &rp, sizeof(rp),
                                 grid_1d_256(static_cast<uint32_t>(dx.numel())));
                    accum_slot_grad(node.in0, dx, true);
                    break;
                }
                case OpType::SOFTMAX: {
                    const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);
                    GpuTensor dx = alloc_tensor(sv.in0.cols, sv.in0.rows);
                    SoftmaxBwdParams sp{
                        static_cast<uint32_t>(sv.in0.rows),
                        static_cast<uint32_t>(sv.in0.cols),
                        axis0 ? 1u : 0u,
                        0u
                    };
                    const uint32_t gx = static_cast<uint32_t>(axis0 ? sv.in0.cols : sv.in0.rows);
                    hal.dispatch(pipe("softmax_bwd", wgpu_shaders::kSoftmaxBwd),
                                 {sv.out.buf, dy.buf, dx.buf}, &sp, sizeof(sp), gx, 1u, 1u);
                    accum_slot_grad(node.in0, dx, true);
                    break;
                }
                case OpType::CONCAT: {
                    const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);
                    std::vector<std::pair<std::string, const GpuTensor*>> ins;
                    ins.push_back({node.in0, &sv.in0});
                    if (!node.in1.empty()) ins.push_back({node.in1, &sv.in1});
                    if (!node.in2.empty()) ins.push_back({node.in2, &sv.in2});
                    if (axis0) {
                        size_t byte_off = 0;
                        for (const auto& [sname, tin] : ins) {
                            const size_t bytes = tin->numel() * sizeof(float);
                            if (!sname.empty() && sname != "inputs" && sname != "tokens") {
                                GpuTensor dg = alloc_tensor(tin->cols, tin->rows);
                                hal.copy_buffer(dy.buf, byte_off, dg.buf, 0, bytes);
                                accum_slot_grad(sname, dg, true);
                            }
                            byte_off += bytes;
                        }
                    } else {
                        int col_off = 0;
                        for (const auto& [sname, tin] : ins) {
                            if (!sname.empty() && sname != "inputs" && sname != "tokens") {
                                GpuTensor dg = alloc_tensor(tin->cols, tin->rows);
                                SliceParams sp{
                                    static_cast<uint32_t>(dy.rows),
                                    static_cast<uint32_t>(dy.cols),
                                    static_cast<uint32_t>(col_off),
                                    static_cast<uint32_t>(tin->cols)
                                };
                                hal.dispatch(pipe("slice_feat", wgpu_shaders::kSliceFeat), {dy.buf, dg.buf},
                                             &sp, sizeof(sp), grid_1d_256(static_cast<uint32_t>(dg.numel())));
                                accum_slot_grad(sname, dg, true);
                            }
                            col_off += tin->cols;
                        }
                    }
                    break;
                }
                case OpType::SLICE: {
                    if (!node.in0.empty() && node.in0 != "inputs" && node.in0 != "tokens") {
                        GpuTensor dx = alloc_tensor(sv.in0.cols, sv.in0.rows);
                        SliceParams sp{
                            static_cast<uint32_t>(sv.in0.rows),
                            static_cast<uint32_t>(sv.in0.cols),
                            static_cast<uint32_t>(node.attr.slice_offset),
                            static_cast<uint32_t>(node.attr.slice_len)
                        };
                        hal.dispatch(pipe("slice_feat_bwd", wgpu_shaders::kSliceFeatBwd), {dy.buf, dx.buf},
                                     &sp, sizeof(sp), grid_1d_256(static_cast<uint32_t>(dx.numel())));
                        accum_slot_grad(node.in0, dx, true);
                    }
                    break;
                }
                case OpType::REPEAT: {
                    if (!node.in0.empty() && node.in0 != "inputs" && node.in0 != "tokens") {
                        const int rep    = node.attr.repeats;
                        const int rdim   = node.attr.reshape_dim;
                        const bool axis0 = (node.attr.axis == 0 || node.attr.axis == -2);
                        GpuTensor dx     = alloc_tensor(sv.in0.cols, sv.in0.rows);
                        if ((rep <= 0 && rdim > 0) || (rep == 1 && rdim > 0 && rdim != sv.in0.cols)) {
                            hal.copy_buffer(dy.buf, 0, dx.buf, 0, dx.numel() * sizeof(float));
                        } else {
                            const int k = std::max(1, rep);
                            uint32_t mode = 2u;
                            if (axis0) mode = 0u;
                            else if (rdim > 0 && k > 1 && (sv.in0.cols % rdim) == 0) mode = 1u;
                            RepeatBwdParams rp{
                                static_cast<uint32_t>(sv.in0.rows),
                                static_cast<uint32_t>(sv.in0.cols),
                                static_cast<uint32_t>(k),
                                static_cast<uint32_t>(std::max(1, rdim)),
                                mode, 0u, 0u, 0u
                            };
                            hal.dispatch(pipe("repeat_bwd", wgpu_shaders::kRepeatBwd), {dy.buf, dx.buf},
                                         &rp, sizeof(rp), grid_1d_256(static_cast<uint32_t>(dx.numel())));
                        }
                        accum_slot_grad(node.in0, dx, true);
                    }
                    break;
                }
                case OpType::SPATIAL_2D: {
                    if (!node.in0.empty() && node.in0 != "inputs" && node.in0 != "tokens") {
                        int N = 1, H_in = 1, W_in = 1;
                        resolve_spatial_dims(sv.in0.rows, node.attr.in_h, node.attr.in_w, N, H_in, W_in);
                        const int C   = sv.in0.cols;
                        const int kh  = (node.attr.kernel_h > 0) ? node.attr.kernel_h : ((node.attr.kernel_size > 0) ? node.attr.kernel_size : 2);
                        const int kw  = (node.attr.kernel_w > 0) ? node.attr.kernel_w : ((node.attr.kernel_size > 0) ? node.attr.kernel_size : kh);
                        const int st  = std::max(1, node.attr.stride);
                        const int pad = std::max(0, node.attr.padding);
                        const int sf  = std::max(1, node.attr.scale_factor);
                        int H_out = H_in, W_out = W_in;
                        if (node.attr.spatial_mode == 2) {
                            H_out = H_in * sf;
                            W_out = W_in * sf;
                        } else {
                            H_out = std::max(1, (H_in + 2 * pad - kh) / st + 1);
                            W_out = std::max(1, (W_in + 2 * pad - kw) / st + 1);
                        }
                        GpuTensor dx = alloc_tensor(C, sv.in0.rows);
                        Spatial2DParams p{
                            static_cast<uint32_t>(N),
                            static_cast<uint32_t>(H_in),
                            static_cast<uint32_t>(W_in),
                            static_cast<uint32_t>(C),
                            static_cast<uint32_t>(H_out),
                            static_cast<uint32_t>(W_out),
                            static_cast<uint32_t>(kh),
                            static_cast<uint32_t>(kw),
                            static_cast<uint32_t>(st),
                            static_cast<uint32_t>(pad),
                            static_cast<uint32_t>(sf),
                            static_cast<uint32_t>(node.attr.spatial_mode)
                        };
                        hal.dispatch(pipe("spatial_2d_bwd", wgpu_shaders::kSpatial2DBwd),
                                     {sv.in0.buf, dy.buf, dx.buf}, &p, sizeof(p),
                                     grid_1d_256(static_cast<uint32_t>(dx.numel())));
                        accum_slot_grad(node.in0, dx, true);
                    }
                    break;
                }
                case OpType::CONV1D: {
                    const GpuWeight* w = find_weight(node.weight);
                    if (!w || w->dtype != DType::F32) {
                        std::fprintf(stderr, "[llmoo/wgpu] Backward error: weight '%s' for CONV1D #%d missing or non-F32\n",
                                     node.weight.c_str(), i);
                        return false;
                    }
                    int w_cin = sv.in0.cols, K = 1, cout_c = w->rows;
                    if (w->dims.size() == 3) {
                        w_cin  = static_cast<int>(w->dims[0]);
                        K      = static_cast<int>(w->dims[1]);
                        cout_c = static_cast<int>(w->dims[2]);
                    } else if (w->cols > 0 && w_cin > 0 && (w->cols % w_cin) == 0) {
                        K = w->cols / w_cin;
                    }
                    const int stride = std::max(1, node.attr.stride);
                    const int pad    = std::max(0, node.attr.padding);
                    const int dil    = std::max(1, node.attr.dilation);
                    const int groups = std::max(1, node.attr.groups);
                    const int eff_k  = (K - 1) * dil + 1;
                    const int l_out  = std::max(1, (sv.in0.rows + 2 * pad - eff_k) / stride + 1);

                    if (!is_weight_frozen(w->name, train_cfg.frozen_weights)) {
                        bool acc = false;
                        auto& gw = get_or_alloc_wgrad(w->name, *w, acc);
                        Conv1DParams dp{
                            static_cast<uint32_t>(sv.in0.rows), static_cast<uint32_t>(sv.in0.cols),
                            static_cast<uint32_t>(l_out),       static_cast<uint32_t>(cout_c),
                            static_cast<uint32_t>(K),           static_cast<uint32_t>(stride),
                            static_cast<uint32_t>(pad),         static_cast<uint32_t>(dil),
                            static_cast<uint32_t>(groups),      static_cast<uint32_t>(w_cin),
                            0u, acc ? 1u : 0u
                        };
                        hal.dispatch(pipe("conv1d_bwd_dw", wgpu_shaders::kConv1DBwdDw),
                                     {sv.in0.buf, dy.buf, gw.buf}, &dp, sizeof(dp),
                                     grid_1d_256(static_cast<uint32_t>(cout_c * K * w_cin)));
                    }
                    if (!node.bias.empty()) {
                        const GpuWeight* b = find_weight(node.bias);
                        if (b && b->dtype == DType::F32 && !is_weight_frozen(b->name, train_cfg.frozen_weights)) {
                            bool acc = false;
                            auto& gb = get_or_alloc_wgrad(b->name, *b, acc);
                            BwdDbParams bp{static_cast<uint32_t>(l_out), static_cast<uint32_t>(cout_c), acc ? 1u : 0u, 0u};
                            hal.dispatch(pipe("linear_bwd_dbias", wgpu_shaders::kLinearBwdDbias),
                                         {dy.buf, gb.buf}, &bp, sizeof(bp), static_cast<uint32_t>(cout_c), 1u, 1u);
                        }
                    }
                    if (!node.in0.empty() && node.in0 != "inputs" && node.in0 != "tokens") {
                        GpuTensor dx = alloc_tensor(sv.in0.cols, sv.in0.rows);
                        Conv1DParams dp{
                            static_cast<uint32_t>(sv.in0.rows), static_cast<uint32_t>(sv.in0.cols),
                            static_cast<uint32_t>(l_out),       static_cast<uint32_t>(cout_c),
                            static_cast<uint32_t>(K),           static_cast<uint32_t>(stride),
                            static_cast<uint32_t>(pad),         static_cast<uint32_t>(dil),
                            static_cast<uint32_t>(groups),      static_cast<uint32_t>(w_cin),
                            0u, 0u
                        };
                        hal.dispatch(pipe("conv1d_bwd_dx", wgpu_shaders::kConv1DBwdDx),
                                     {dy.buf, w->buf, dx.buf}, &dp, sizeof(dp),
                                     grid_1d_256(static_cast<uint32_t>(dx.numel())));
                        accum_slot_grad(node.in0, dx, true);
                    }
                    break;
                }
                case OpType::CONV2D: {
                    const GpuWeight* w = find_weight(node.weight);
                    if (!w || w->dtype != DType::F32) {
                        std::fprintf(stderr, "[llmoo/wgpu] Backward error: weight '%s' for CONV2D #%d missing or non-F32\n",
                                     node.weight.c_str(), i);
                        return false;
                    }
                    int N = 1, H_in = 1, W_in = 1;
                    resolve_spatial_dims(sv.in0.rows, node.attr.in_h, node.attr.in_w, N, H_in, W_in);
                    const int C_in   = sv.in0.cols;
                    const int groups = std::max(1, node.attr.groups);
                    const int cin_g  = std::max(1, C_in / groups);
                    int w_cin = cin_g, KH = node.attr.kernel_h, KW = node.attr.kernel_w, C_out = w->rows;
                    if (w->dims.size() == 4) {
                        w_cin = static_cast<int>(w->dims[0]);
                        if (KH <= 0) KH = static_cast<int>(w->dims[1]);
                        if (KW <= 0) KW = static_cast<int>(w->dims[2]);
                        C_out = static_cast<int>(w->dims[3]);
                    } else if (w->dims.size() == 3) {
                        w_cin = static_cast<int>(w->dims[0]);
                        C_out = static_cast<int>(w->dims[2]);
                        const int kk = static_cast<int>(w->dims[1]);
                        if (KH <= 0 && KW <= 0) {
                            KH = (node.attr.kernel_size > 0) ? node.attr.kernel_size
                                                             : std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(kk)))));
                            KW = std::max(1, kk / KH);
                        } else if (KH <= 0) KH = std::max(1, kk / KW);
                        else if (KW <= 0) KW = std::max(1, kk / KH);
                    } else if (w->dims.size() == 2) {
                        C_out = static_cast<int>(w->dims[1]);
                        const int kk = std::max(1, static_cast<int>(w->dims[0]) / std::max(1, cin_g));
                        if (KH <= 0 && KW <= 0) {
                            KH = (node.attr.kernel_size > 0) ? node.attr.kernel_size
                                                             : std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(kk)))));
                            KW = std::max(1, kk / KH);
                        } else if (KH <= 0) KH = std::max(1, kk / KW);
                        else if (KW <= 0) KW = std::max(1, kk / KH);
                    }
                    if (KH <= 0) KH = (node.attr.kernel_size > 0) ? node.attr.kernel_size : 1;
                    if (KW <= 0) KW = (node.attr.kernel_size > 0) ? node.attr.kernel_size : KH;

                    const int st    = std::max(1, node.attr.stride);
                    const int pad   = std::max(0, node.attr.padding);
                    const int dil   = std::max(1, node.attr.dilation);
                    const int H_out = std::max(1, (H_in + 2 * pad - ((KH - 1) * dil + 1)) / st + 1);
                    const int W_out = std::max(1, (W_in + 2 * pad - ((KW - 1) * dil + 1)) / st + 1);

                    if (!is_weight_frozen(w->name, train_cfg.frozen_weights)) {
                        bool acc = false;
                        auto& gw = get_or_alloc_wgrad(w->name, *w, acc);
                        Conv2DNhwcParams dp{
                            static_cast<uint32_t>(N),     static_cast<uint32_t>(H_in),
                            static_cast<uint32_t>(W_in),  static_cast<uint32_t>(C_in),
                            static_cast<uint32_t>(H_out), static_cast<uint32_t>(W_out),
                            static_cast<uint32_t>(C_out), static_cast<uint32_t>(KH),
                            static_cast<uint32_t>(KW),    static_cast<uint32_t>(st),
                            static_cast<uint32_t>(pad),   static_cast<uint32_t>(dil),
                            static_cast<uint32_t>(groups),static_cast<uint32_t>(w_cin),
                            0u, acc ? 1u : 0u
                        };
                        hal.dispatch(pipe("conv2d_bwd_dw", wgpu_shaders::kConv2DBwdDw),
                                     {sv.in0.buf, dy.buf, gw.buf}, &dp, sizeof(dp),
                                     grid_1d_256(static_cast<uint32_t>(C_out * KH * KW * w_cin)));
                    }
                    if (!node.bias.empty()) {
                        const GpuWeight* b = find_weight(node.bias);
                        if (b && b->dtype == DType::F32 && !is_weight_frozen(b->name, train_cfg.frozen_weights)) {
                            bool acc = false;
                            auto& gb = get_or_alloc_wgrad(b->name, *b, acc);
                            BwdDbParams bp{static_cast<uint32_t>(N * H_out * W_out), static_cast<uint32_t>(C_out), acc ? 1u : 0u, 0u};
                            hal.dispatch(pipe("linear_bwd_dbias", wgpu_shaders::kLinearBwdDbias),
                                         {dy.buf, gb.buf}, &bp, sizeof(bp), static_cast<uint32_t>(C_out), 1u, 1u);
                        }
                    }
                    if (!node.in0.empty() && node.in0 != "inputs" && node.in0 != "tokens") {
                        GpuTensor dx = alloc_tensor(C_in, sv.in0.rows);
                        Conv2DNhwcParams dp{
                            static_cast<uint32_t>(N),     static_cast<uint32_t>(H_in),
                            static_cast<uint32_t>(W_in),  static_cast<uint32_t>(C_in),
                            static_cast<uint32_t>(H_out), static_cast<uint32_t>(W_out),
                            static_cast<uint32_t>(C_out), static_cast<uint32_t>(KH),
                            static_cast<uint32_t>(KW),    static_cast<uint32_t>(st),
                            static_cast<uint32_t>(pad),   static_cast<uint32_t>(dil),
                            static_cast<uint32_t>(groups),static_cast<uint32_t>(w_cin),
                            0u, 0u
                        };
                        hal.dispatch(pipe("conv2d_bwd_dx", wgpu_shaders::kConv2DBwdDx),
                                     {dy.buf, w->buf, dx.buf}, &dp, sizeof(dp),
                                     grid_1d_256(static_cast<uint32_t>(dx.numel())));
                        accum_slot_grad(node.in0, dx, true);
                    }
                    break;
                }
                case OpType::ROPE_NEOX: {
                    const OpShapeInfo* sh = (static_cast<size_t>(i) < compiled.op_shapes.size())
                                                ? &compiled.op_shapes[static_cast<size_t>(i)] : nullptr;
                    const int hd = (sh && sh->head_dim > 0) ? sh->head_dim
                                 : ((node.attr.head_dim > 0) ? node.attr.head_dim : cfg.get_int("head_dim", 64));
                    const int nh = sv.in0.cols / std::max(1, hd);
                    const int rope_dims = std::max(2, static_cast<int>(std::lround(static_cast<float>(hd) * node.attr.rope_rotary)));
                    const float rbase   = (sh && sh->rope_base > 0.0f) ? sh->rope_base : cfg.get_float("rope_base", 10000.0f);
                    const float fscale  = cfg.get_float("rope_freq_scale", 1.0f);
                    const GpuWeight* freqs = node.weight.empty() ? nullptr : find_weight(node.weight);

                    GpuTensor dx = alloc_tensor(sv.in0.cols, sv.in0.rows);
                    const uint32_t total_pairs = static_cast<uint32_t>(sv.in0.rows * nh * (hd / 2));
                    if (node.attr.rope_2d && rope_dims >= 4) {
                        int N_unused = 1, H = 1, W = 1;
                        resolve_spatial_dims(sv.in0.rows, node.attr.in_h, node.attr.in_w, N_unused, H, W);
                        Rope2DParams p{
                            static_cast<uint32_t>(sv.in0.rows),
                            static_cast<uint32_t>(nh),
                            static_cast<uint32_t>(hd),
                            static_cast<uint32_t>(rope_dims),
                            static_cast<uint32_t>(H),
                            static_cast<uint32_t>(W),
                            node.attr.rope_interleaved ? 1u : 0u,
                            freqs ? 1u : 0u,
                            freqs ? static_cast<uint32_t>(freqs->numel) : 0u,
                            rbase, 1u, 0u // inverse = 1
                        };
                        hal.dispatch(pipe("rope_2d", wgpu_shaders::kRope2D),
                                     {dy.buf, freqs ? freqs->buf : hal.dummy_buffer(), dx.buf},
                                     &p, sizeof(p), grid_1d_256(total_pairs));
                    } else {
                        RopeParams p{
                            static_cast<uint32_t>(sv.in0.rows),
                            static_cast<uint32_t>(nh),
                            static_cast<uint32_t>(hd),
                            static_cast<uint32_t>(rope_dims),
                            0u,
                            node.attr.rope_interleaved ? 1u : 0u,
                            freqs ? 1u : 0u,
                            freqs ? static_cast<uint32_t>(freqs->numel) : 0u,
                            rbase, fscale, 1u, 0u // inverse = 1
                        };
                        hal.dispatch(pipe("rope", wgpu_shaders::kRope),
                                     {dy.buf, freqs ? freqs->buf : hal.dummy_buffer(), dx.buf},
                                     &p, sizeof(p), grid_1d_256(total_pairs));
                    }
                    accum_slot_grad(node.in0, dx, true);
                    break;
                }
                case OpType::CACHE_APPEND:
                case OpType::CACHE_RING:
                case OpType::CACHE_SET: {
                    accum_slot_grad(node.in0, dy, true);
                    break;
                }
                case OpType::GQA_ATTENTION:
                case OpType::BIDIR_ATTENTION:
                case OpType::CROSS_ATTENTION: {
                    const OpShapeInfo* sh = (static_cast<size_t>(i) < compiled.op_shapes.size())
                                                ? &compiled.op_shapes[static_cast<size_t>(i)] : nullptr;
                    const int nh = (node.attr.n_head > 0) ? node.attr.n_head
                                 : ((sh && sh->n_head > 0) ? sh->n_head : std::max(1, cfg.get_int("n_head", 1)));
                    const int hd = (node.attr.head_dim > 0) ? node.attr.head_dim
                                 : ((sh && sh->head_dim > 0) ? sh->head_dim : (sv.in0.cols / nh));
                    const int nkv = (node.op == OpType::BIDIR_ATTENTION)
                                        ? std::max(1, sv.in1.cols / hd)
                                        : ((node.attr.n_head_kv > 0) ? node.attr.n_head_kv
                                                                     : ((sh && sh->n_head_kv > 0) ? sh->n_head_kv : std::max(1, sv.in1.cols / hd)));
                    const float sc = (node.attr.scale > 0.0f) ? node.attr.scale
                                   : ((sh && sh->scale > 0.0f) ? sh->scale : (1.0f / std::sqrt(static_cast<float>(hd))));
                    const uint32_t causal = (node.op == OpType::GQA_ATTENTION) ? 1u : 0u;

                    GpuTensor dq = alloc_tensor(sv.in0.cols, sv.in0.rows);
                    GpuTensor dk = alloc_tensor(sv.in1.cols, sv.in1.rows);
                    GpuTensor dv = alloc_tensor(sv.in2.cols, sv.in2.rows);
                    AttnBwdParams ap{
                        static_cast<uint32_t>(sv.in0.rows),
                        static_cast<uint32_t>(nh),
                        static_cast<uint32_t>(nkv),
                        static_cast<uint32_t>(hd),
                        causal, sc,
                        static_cast<uint32_t>(sv.in1.rows),
                        0u
                    };
                    hal.dispatch(pipe("attn_bwd_dq", wgpu_shaders::kAttentionBwdDq),
                                 {sv.in0.buf, sv.in1.buf, sv.in2.buf, dy.buf, dq.buf},
                                 &ap, sizeof(ap), static_cast<uint32_t>(nh), static_cast<uint32_t>(sv.in0.rows), 1u);
                    hal.dispatch(pipe("attn_bwd_dkv", wgpu_shaders::kAttentionBwdDkv),
                                 {sv.in0.buf, sv.in1.buf, sv.in2.buf, dy.buf, dk.buf, dv.buf},
                                 &ap, sizeof(ap), static_cast<uint32_t>(nkv), static_cast<uint32_t>(sv.in1.rows), 1u);
                    accum_slot_grad(node.in0, dq, true);
                    accum_slot_grad(node.in1, dk, true);
                    accum_slot_grad(node.in2, dv, true);
                    break;
                }
                case OpType::EMBEDDING: {
                    const GpuWeight* w = find_weight(node.weight);
                    if (w && w->dtype == DType::F32 && tokens_buf.valid() && n_tokens > 0 &&
                        !is_weight_frozen(w->name, train_cfg.frozen_weights)) {
                        bool acc = false;
                        auto& gw = get_or_alloc_wgrad(w->name, *w, acc);
                        if (!acc) {
                            hal.clear_buffer(gw.buf, 0, gw.numel() * sizeof(float));
                        }
                        EmbParams ep{
                            static_cast<uint32_t>(n_tokens),
                            static_cast<uint32_t>(w->cols),
                            static_cast<uint32_t>(w->rows),
                            0u
                        };
                        hal.dispatch(pipe("emb_bwd", wgpu_shaders::kEmbeddingBwd),
                                     {tokens_buf, dy.buf, gw.buf}, &ep, sizeof(ep),
                                     grid_1d_256(static_cast<uint32_t>(w->cols)));
                    }
                    break;
                }
                case OpType::TRANSPOSE: {
                    GpuTensor dx = alloc_tensor(sv.in0.cols, sv.in0.rows);
                    Dim2Params tp{static_cast<uint32_t>(dy.rows), static_cast<uint32_t>(dy.cols), 0u, 0u};
                    hal.dispatch(pipe("transpose_2d", wgpu_shaders::kTranspose2D), {dy.buf, dx.buf},
                                 &tp, sizeof(tp), grid_1d_256(static_cast<uint32_t>(dy.numel())));
                    accum_slot_grad(node.in0, dx, true);
                    break;
                }
                case OpType::SPATIAL_MERGE: {
                    GpuTensor dx = alloc_tensor(sv.in0.cols, sv.in0.rows);
                    hal.copy_buffer(dy.buf, 0, dx.buf, 0, dy.numel() * sizeof(float));
                    accum_slot_grad(node.in0, dx, true);
                    break;
                }
                default: {
                    std::fprintf(stderr,
                                 "[llmoo/wgpu] Backward error: operator '%s' (op #%d) is non-differentiable or unsupported in autograd\n",
                                 op_type_name(node.op), i);
                    return false;
                }
            }
        }

        // Optional global gradient norm clipping on GPU
        float grad_scale = 1.0f;
        if (max_grad_norm > 0.0f && !weight_grads.empty()) {
            double total_sq = 0.0;
            constexpr uint32_t kNormWg = 64u;
            ensure_buf(d_norm_part, kNormWg * sizeof(float), "llmoo_norm_part");
            std::vector<float> h_part(kNormWg, 0.0f);
            for (const auto& [pname, g] : weight_grads) {
                if (is_weight_frozen(pname, train_cfg.frozen_weights)) continue;
                const uint32_t n = static_cast<uint32_t>(g.numel());
                const uint32_t gx = std::min(kNormWg, div_ceil_u32(n, 256u));
                GradNormParams np{n, 0u, 0u, 0u};
                hal.dispatch(pipe("grad_norm_sq", wgpu_shaders::kGradNormSq),
                             {g.buf, d_norm_part}, &np, sizeof(np), gx, 1u, 1u);
                if (!hal.read_buffer(d_norm_part, h_part.data(), gx * sizeof(float), 0)) return false;
                for (uint32_t k = 0; k < gx; ++k) total_sq += static_cast<double>(h_part[k]);
            }
            const double norm = std::sqrt(total_sq);
            if (norm > static_cast<double>(max_grad_norm) && norm > 1e-12) {
                grad_scale = static_cast<float>(static_cast<double>(max_grad_norm) / norm);
            }
        }

        // Optimizer update on GPU (AdamW / SGD)
        adam_step += 1;
        const float bc1 = 1.0f - std::pow(train_cfg.beta1, static_cast<float>(adam_step));
        const float bc2 = 1.0f - std::pow(train_cfg.beta2, static_cast<float>(adam_step));

        for (const auto& [pname, g] : weight_grads) {
            if (is_weight_frozen(pname, train_cfg.frozen_weights)) continue;
            auto wit = weights.find(pname);
            if (wit == weights.end() || wit->second.dtype != DType::F32) continue;
            auto& w = wit->second;
            const uint32_t n = static_cast<uint32_t>(w.numel);

            if (train_cfg.optimizer == OptimizerType::SGD) {
                SgdParams sp{n, 0u, train_cfg.lr, train_cfg.weight_decay, 0.0f, grad_scale, 0u, 0u};
                hal.dispatch(pipe("sgd_step", wgpu_shaders::kSgd),
                             {g.buf, w.buf, hal.dummy_buffer()}, &sp, sizeof(sp), grid_1d_256(n));
            } else {
                auto& mb = adam_m[pname];
                auto& vb = adam_v[pname];
                if (!mb.valid()) {
                    mb = hal.create_buffer(w.numel * sizeof(float), wgpu_hal::BUF_DEFAULT, "llmoo_adam_m");
                    hal.clear_buffer(mb);
                }
                if (!vb.valid()) {
                    vb = hal.create_buffer(w.numel * sizeof(float), wgpu_hal::BUF_DEFAULT, "llmoo_adam_v");
                    hal.clear_buffer(vb);
                }
                AdamWParams ap{
                    n, 0u,
                    train_cfg.lr,
                    train_cfg.weight_decay,
                    train_cfg.beta1,
                    train_cfg.beta2,
                    train_cfg.eps,
                    bc1, bc2, grad_scale,
                    0u, 0u
                };
                hal.dispatch(pipe("adamw_step", wgpu_shaders::kAdamW),
                             {g.buf, w.buf, mb, vb}, &ap, sizeof(ap), grid_1d_256(n));
            }
        }
        return true;
    }

    int resolve_input_dim(const CompiledIR& compiled) const {
        if (auto it = compiled.slot_feature_dims.find("inputs");
            it != compiled.slot_feature_dims.end() && it->second > 0) {
            return it->second;
        }
        return cfg.get_any_or<int>({"input_dim", "in_dim"}, 0);
    }

    bool execute_tokens_internal(const CompiledIR&           compiled,
                                 const std::vector<int32_t>& tokens,
                                 int                         n_past,
                                 GpuTensor&                  out_logits_tensor) {
        if (!hal.is_ready() || tokens.empty()) return false;
        const size_t tok_bytes = tokens.size() * sizeof(int32_t);
        ensure_buf(d_tokens, tok_bytes, "llmoo_tokens");
        if (!hal.write_buffer(d_tokens, tokens.data(), tok_bytes, 0)) return false;

        ExecCtx ctx;
        ctx.batch      = static_cast<int>(tokens.size());
        ctx.n_past     = n_past;
        ctx.tokens_buf = d_tokens;
        ctx.n_tokens   = static_cast<int>(tokens.size());
        ctx.compiled   = &compiled;

        const int slice_op = (tokens.size() > 1 && compiled.prefill_last_token_slice_op > 0 &&
                              !compiled.slice_live_slots.empty())
                                 ? compiled.prefill_last_token_slice_op
                                 : -1;

        execute_compiled_plan(compiled, ctx, slice_op);

        auto it = ctx.slots.find("logits");
        if (it == ctx.slots.end() || it->second.rows <= 0 || it->second.cols <= 0) return false;
        out_logits_tensor = it->second;
        return true;
    }

    // Pre-warm active WGSL pipelines for ops/dtypes in `compiled` so first prompt has zero JIT spike
    void prewarm_pipelines(const CompiledIR& compiled) {
        if (!hal.is_ready()) return;
        pipe("argmax", wgpu_shaders::kArgmax);
        pipe("argmax_stage1", wgpu_shaders::kArgmaxStage1);
        pipe("argmax_stage2", wgpu_shaders::kArgmaxStage2);
        pipe("add_inplace", wgpu_shaders::kAddInplace);

        bool any_sharded = false;
        for (const auto& [_, w] : weights) {
            if (!w.shards.empty()) { any_sharded = true; break; }
        }
        if (any_sharded) {
            pipe("paste_cols", wgpu_shaders::kPasteCols);
        }

        bool any_f16_cache = false;
        for (const auto& [_, bank] : caches) {
            if (bank.is_f16) { any_f16_cache = true; break; }
        }

        auto warm_linear_weight = [&](const GpuWeight* w) {
            if (!w) return;
            if (w->is_mlx_affine) {
                if (w->mlx_bits == 8) {
                    pipe("gemv_mlx8_vec4", wgpu_shaders::kGemvMlx8Vec4);
                    pipe("gemm_mlx8_tiled32x64", wgpu_shaders::kGemmMlx8Tiled32x64);
                    pipe("gemm_mlx8_tiled64x64", wgpu_shaders::kGemmMlx8Tiled64x64);
                } else if (w->mlx_bits == 4) {
                    pipe("gemv_mlx4_vec4", wgpu_shaders::kGemvMlx4Vec4);
                    pipe("gemm_mlx4_tiled32x64", wgpu_shaders::kGemmMlx4Tiled32x64);
                    pipe("gemm_mlx4_tiled64x64", wgpu_shaders::kGemmMlx4Tiled64x64);
                }
                return;
            }
            if (w->is_split_quant) {
                if (w->dtype == DType::Q8_0) {
                    pipe("gemv_q8_0_vec4", wgpu_shaders::kGemvQ8_0Vec4);
                    pipe("gemm_q8_0_tiled32x64", wgpu_shaders::kGemmQ8_0Tiled32x64);
                    pipe("gemm_q8_0_tiled64x64", wgpu_shaders::kGemmQ8_0Tiled64x64);
                } else if (w->dtype == DType::Q4_0) {
                    pipe("gemv_q4_0_vec4", wgpu_shaders::kGemvQ4_0Vec4);
                    pipe("gemm_q4_0_tiled32x64", wgpu_shaders::kGemmQ4_0Tiled32x64);
                } else if (w->dtype == DType::Q5_0) {
                    pipe("gemv_q5_0_vec4", wgpu_shaders::kGemvQ5_0Vec4);
                    pipe("gemm_q5_0_tiled32x64", wgpu_shaders::kGemmQ5_0Tiled32x64);
                } else if (w->dtype == DType::Q6_K) {
                    pipe("gemv_q6_k_vec4", wgpu_shaders::kGemvQ6_KVec4);
                    pipe("gemm_q6_k_tiled32x64", wgpu_shaders::kGemmQ6_KTiled32x64);
                } else if (w->dtype == DType::Q2_K) {
                    pipe("gemv_q2_k_vec4", wgpu_shaders::kGemvQ2_KVec4);
                    pipe("gemm_q2_k_tiled32x64", wgpu_shaders::kGemmQ2_KTiled32x64);
                } else if (w->dtype == DType::Q3_K) {
                    pipe("gemv_q3_k_vec4", wgpu_shaders::kGemvQ3_KVec4);
                    pipe("gemm_q3_k_tiled32x64", wgpu_shaders::kGemmQ3_KTiled32x64);
                } else if (w->dtype == DType::IQ4_NL) {
                    pipe("gemv_iq4_nl_vec4", wgpu_shaders::kGemvIQ4_NLVec4);
                    pipe("gemm_iq4_nl_tiled32x64", wgpu_shaders::kGemmIQ4_NLTiled32x64);
                } else if (w->dtype == DType::IQ4_XS) {
                    pipe("gemv_iq4_xs_vec4", wgpu_shaders::kGemvIQ4_XSVec4);
                    pipe("gemm_iq4_xs_tiled32x64", wgpu_shaders::kGemmIQ4_XSTiled32x64);
                }
                return;
            }
            switch (w->dtype) {
                case DType::F32:
                    pipe("gemv_f32_vec4", wgpu_shaders::kGemvF32Vec4);
                    pipe("gemm_f32_tiled32x64", wgpu_shaders::kGemmF32Tiled32x64);
                    break;
                case DType::F16:
                    pipe("gemv_f16_vec4", wgpu_shaders::kGemvF16Vec4);
                    pipe("gemm_f16_tiled32x64", wgpu_shaders::kGemmF16Tiled32x64);
                    break;
                case DType::BF16:
                    pipe("gemv_bf16_vec4", wgpu_shaders::kGemvBF16Vec4);
                    pipe("gemm_bf16_tiled32x64", wgpu_shaders::kGemmBF16Tiled32x64);
                    break;
                case DType::Q4_K:
                    pipe("gemv_q4_k_vec4", wgpu_shaders::kGemvQ4_KVec4);
                    pipe("gemm_q4_k_tiled32x64", wgpu_shaders::kGemmQ4_KTiled32x64);
                    break;
                case DType::Q5_K:
                    pipe("gemv_q5_k_vec4", wgpu_shaders::kGemvQ5_KVec4);
                    pipe("gemm_q5_k_tiled32x64", wgpu_shaders::kGemmQ5_KTiled32x64);
                    break;
                default:
                    break;
            }
        };

        for (const auto& op : compiled.ir.ops) {
            switch (op.op) {
                case OpType::EMBEDDING: {
                    const GpuWeight* w = find_weight(op.weight);
                    if (!w) break;
                    if (w->is_mlx_affine) {
                        pipe("emb_mlx_affine", wgpu_shaders::kEmbeddingMlxAffine);
                    } else if (w->is_split_quant) {
                        if (w->dtype == DType::Q8_0)        pipe("emb_q8_0_split",   wgpu_shaders::kEmbeddingQ8_0Split);
                        else if (w->dtype == DType::Q4_0)   pipe("emb_q4_0_split",   wgpu_shaders::kEmbeddingQ4_0Split);
                        else if (w->dtype == DType::Q5_0)   pipe("emb_q5_0_split",   wgpu_shaders::kEmbeddingQ5_0Split);
                        else if (w->dtype == DType::Q2_K)   pipe("emb_q2_k_split",   wgpu_shaders::kEmbeddingQ2_KSplit);
                        else if (w->dtype == DType::Q3_K)   pipe("emb_q3_k_split",   wgpu_shaders::kEmbeddingQ3_KSplit);
                        else if (w->dtype == DType::IQ4_NL) pipe("emb_iq4_nl_split", wgpu_shaders::kEmbeddingIQ4_NLSplit);
                        else if (w->dtype == DType::IQ4_XS) pipe("emb_iq4_xs_split", wgpu_shaders::kEmbeddingIQ4_XSSplit);
                        else                                pipe("emb_q6_k_split",   wgpu_shaders::kEmbeddingQ6_KSplit);
                    } else {
                        switch (w->dtype) {
                            case DType::F32:  pipe("emb_f32",  wgpu_shaders::kEmbeddingF32);  break;
                            case DType::F16:  pipe("emb_f16",  wgpu_shaders::kEmbeddingF16);  break;
                            case DType::BF16: pipe("emb_bf16", wgpu_shaders::kEmbeddingBF16); break;
                            case DType::Q4_K: pipe("emb_q4_k", wgpu_shaders::kEmbeddingQ4_K); break;
                            case DType::Q5_K: pipe("emb_q5_k", wgpu_shaders::kEmbeddingQ5_K); break;
                            case DType::Q6_K: pipe("emb_q6_k", wgpu_shaders::kEmbeddingQ6_K); break;
                            default: break;
                        }
                    }
                    break;
                }
                case OpType::LINEAR:
                    warm_linear_weight(find_weight(op.weight));
                    break;
                case OpType::RMS_NORM:
                    pipe("rms_norm", wgpu_shaders::kRmsNorm);
                    break;
                case OpType::LAYER_NORM:
                    pipe("layer_norm", wgpu_shaders::kLayerNorm);
                    break;
                case OpType::ROPE_NEOX:
                    pipe("rope", wgpu_shaders::kRope);
                    break;
                case OpType::CACHE_APPEND:
                case OpType::CACHE_RING:
                    if (any_f16_cache) pipe("cache_write_f16", wgpu_shaders::kCacheWriteF16);
                    else               pipe("cache_write", wgpu_shaders::kCacheWrite);
                    break;
                case OpType::GQA_ATTENTION:
                case OpType::BIDIR_ATTENTION:
                case OpType::CROSS_ATTENTION:
                    if (any_f16_cache) pipe("attention_fast_f16", wgpu_shaders::kAttentionFastF16);
                    else               pipe("attention_fast_f32", wgpu_shaders::kAttentionFastF32);
                    break;
                case OpType::SWIGLU:
                case OpType::GEGLU:
                case OpType::RESIDUAL_ADD:
                case OpType::EW_ADD:
                case OpType::EW_MUL:
                    pipe("binary", wgpu_shaders::kBinary);
                    break;
                case OpType::SCALE:
                case OpType::LOGIT_SOFTCAP:
                case OpType::SILU:
                case OpType::GELU:
                case OpType::RELU:
                case OpType::SIGMOID:
                    pipe("unary", wgpu_shaders::kUnary);
                    break;
                default:
                    break;
            }
        }

        for (const auto& step : compiled.exec_plan) {
            if (step.kind == FusedStepKind::FusedResidualNorm) {
                pipe("fused_residual_rmsnorm", wgpu_shaders::kFusedResidualRmsNorm);
            } else if (step.kind == FusedStepKind::FusedRopeCache) {
                if (any_f16_cache) pipe("rope_cache_f16", wgpu_shaders::kRopeCacheF16);
                else               pipe("rope_cache_f32", wgpu_shaders::kRopeCacheF32);
            } else if (step.kind == FusedStepKind::FusedGateUpSwiGLU ||
                       step.kind == FusedStepKind::FusedGateUpGeGLU) {
                const int g_idx = (step.gate_op_idx >= step.op_begin && step.gate_op_idx < step.op_end)
                                      ? step.gate_op_idx : step.op_begin;
                const GpuWeight* wg = find_weight(compiled.ir.ops[static_cast<size_t>(g_idx)].weight);
                if (!wg || !wg->shards.empty()) continue;
                if (wg->is_mlx_affine) {
                    if (wg->mlx_bits == 8) {
                        pipe("fused_gu_gemv_mlx8", wgpu_shaders::kFusedGateUpGemvMlx8);
                        pipe("fused_gu_gemm_mlx8", wgpu_shaders::kFusedGateUpGemmMlx8);
                        pipe("fused_gu_gemm64x32_mlx8", wgpu_shaders::kFusedGateUpGemm64x32Mlx8);
                    } else if (wg->mlx_bits == 4) {
                        pipe("fused_gu_gemv_mlx4", wgpu_shaders::kFusedGateUpGemvMlx4);
                        pipe("fused_gu_gemm_mlx4", wgpu_shaders::kFusedGateUpGemmMlx4);
                        pipe("fused_gu_gemm64x32_mlx4", wgpu_shaders::kFusedGateUpGemm64x32Mlx4);
                    }
                } else if (wg->is_split_quant) {
                    if (wg->dtype == DType::Q8_0) {
                        pipe("fused_gu_gemv_q8_0", wgpu_shaders::kFusedGateUpGemvQ8_0);
                        pipe("fused_gu_gemm_q8_0", wgpu_shaders::kFusedGateUpGemmQ8_0);
                        pipe("fused_gu_gemm64x32_q8_0", wgpu_shaders::kFusedGateUpGemm64x32Q8_0);
                    } else if (wg->dtype == DType::Q4_0) {
                        pipe("fused_gu_gemv_q4_0", wgpu_shaders::kFusedGateUpGemvQ4_0);
                        pipe("fused_gu_gemm_q4_0", wgpu_shaders::kFusedGateUpGemmQ4_0);
                    } else if (wg->dtype == DType::Q5_0) {
                        pipe("fused_gu_gemv_q5_0", wgpu_shaders::kFusedGateUpGemvQ5_0);
                        pipe("fused_gu_gemm_q5_0", wgpu_shaders::kFusedGateUpGemmQ5_0);
                    } else if (wg->dtype == DType::Q6_K) {
                        pipe("fused_gu_gemv_q6_k", wgpu_shaders::kFusedGateUpGemvQ6_K);
                        pipe("fused_gu_gemm_q6_k", wgpu_shaders::kFusedGateUpGemmQ6_K);
                    } else if (wg->dtype == DType::Q2_K) {
                        pipe("fused_gu_gemv_q2_k", wgpu_shaders::kFusedGateUpGemvQ2_K);
                        pipe("fused_gu_gemm_q2_k", wgpu_shaders::kFusedGateUpGemmQ2_K);
                    } else if (wg->dtype == DType::Q3_K) {
                        pipe("fused_gu_gemv_q3_k", wgpu_shaders::kFusedGateUpGemvQ3_K);
                        pipe("fused_gu_gemm_q3_k", wgpu_shaders::kFusedGateUpGemmQ3_K);
                    } else if (wg->dtype == DType::IQ4_NL) {
                        pipe("fused_gu_gemv_iq4_nl", wgpu_shaders::kFusedGateUpGemvIQ4_NL);
                        pipe("fused_gu_gemm_iq4_nl", wgpu_shaders::kFusedGateUpGemmIQ4_NL);
                    } else if (wg->dtype == DType::IQ4_XS) {
                        pipe("fused_gu_gemv_iq4_xs", wgpu_shaders::kFusedGateUpGemvIQ4_XS);
                        pipe("fused_gu_gemm_iq4_xs", wgpu_shaders::kFusedGateUpGemmIQ4_XS);
                    }
                } else if (wg->dtype == DType::Q4_K) {
                    pipe("fused_gu_gemv_q4_k", wgpu_shaders::kFusedGateUpGemvQ4_K);
                    pipe("fused_gu_gemm_q4_k", wgpu_shaders::kFusedGateUpGemmQ4_K);
                } else if (wg->dtype == DType::Q5_K) {
                    pipe("fused_gu_gemv_q5_k", wgpu_shaders::kFusedGateUpGemvQ5_K);
                    pipe("fused_gu_gemm_q5_k", wgpu_shaders::kFusedGateUpGemmQ5_K);
                } else if (wg->dtype == DType::F16) {
                    pipe("fused_gu_gemv_f16", wgpu_shaders::kFusedGateUpGemvF16);
                    pipe("fused_gu_gemm_f16", wgpu_shaders::kFusedGateUpGemmF16);
                } else if (wg->dtype == DType::F32) {
                    pipe("fused_gu_gemv_f32", wgpu_shaders::kFusedGateUpGemvF32);
                    pipe("fused_gu_gemm_f32", wgpu_shaders::kFusedGateUpGemmF32);
                }
            } else if (step.kind == FusedStepKind::FusedQKV) {
                pipe("split3", wgpu_shaders::kSplit3);
                const auto& nq = compiled.ir.ops[static_cast<size_t>(step.op_begin)];
                const GpuWeight* wq = find_weight(nq.weight);
                if (wq && wq->shards.empty()) {
                    if (wq->is_mlx_affine && wq->mlx_bits == 8) pipe("gemv_qkv_mlx8_vec4", wgpu_shaders::kGemvQkvMlx8Vec4);
                    else if (wq->is_mlx_affine && wq->mlx_bits == 4) pipe("gemv_qkv_mlx4_vec4", wgpu_shaders::kGemvQkvMlx4Vec4);
                    else if (wq->is_split_quant && wq->dtype == DType::Q8_0) pipe("gemv_qkv_q8_0_vec4", wgpu_shaders::kGemvQkvQ8_0Vec4);
                    else if (wq->is_split_quant && wq->dtype == DType::Q5_0) pipe("gemv_qkv_q5_0_vec4", wgpu_shaders::kGemvQkvQ5_0Vec4);
                }
            }
        }
    }
};

// ============================================================================
// WgpuBackend Public Methods
// ============================================================================

WgpuBackend::WgpuBackend() : impl_(std::make_unique<Impl>()) {}
WgpuBackend::~WgpuBackend() = default;

const char* WgpuBackend::name() const {
    return impl_->name_str.c_str();
}

wgpu_hal::WgpuHal& WgpuBackend::hal() noexcept { return impl_->hal; }
const wgpu_hal::WgpuHal& WgpuBackend::hal() const noexcept { return impl_->hal; }

TargetCapabilities WgpuBackend::capabilities() const {
    TargetCapabilities caps;
    caps.target_name        = impl_->name_str;
    caps.supported_ops_mask = 0;
    caps.allow_op(OpType::EMBEDDING);
    caps.allow_op(OpType::RMS_NORM);
    caps.allow_op(OpType::LINEAR);
    caps.allow_op(OpType::ROPE_NEOX);
    caps.allow_op(OpType::CACHE_APPEND);
    caps.allow_op(OpType::CACHE_RING);
    caps.allow_op(OpType::CACHE_SET);
    caps.allow_op(OpType::GQA_ATTENTION);
    caps.allow_op(OpType::BIDIR_ATTENTION);
    caps.allow_op(OpType::SWIGLU);
    caps.allow_op(OpType::GEGLU);
    caps.allow_op(OpType::LAYER_NORM);
    caps.allow_op(OpType::SLICE_QKV);
    caps.allow_op(OpType::SPATIAL_MERGE);
    caps.allow_op(OpType::LOGIT_SOFTCAP);
    caps.allow_op(OpType::RELU);
    caps.allow_op(OpType::GELU);
    caps.allow_op(OpType::SILU);
    caps.allow_op(OpType::SIGMOID);
    caps.allow_op(OpType::EW_MUL);
    caps.allow_op(OpType::EW_ADD);
    caps.allow_op(OpType::SCALE);
    caps.allow_op(OpType::SLICE);
    caps.allow_op(OpType::CONV1D);
    caps.allow_op(OpType::CROSS_ATTENTION);
    caps.allow_op(OpType::MEAN_POOL);
    caps.allow_op(OpType::L2_NORM);
    caps.allow_op(OpType::TRANSPOSE);
    caps.allow_op(OpType::RESIDUAL_ADD);
    caps.allow_op(OpType::TANH);
    caps.allow_op(OpType::EXP);
    caps.allow_op(OpType::LOG);
    caps.allow_op(OpType::SQRT);
    caps.allow_op(OpType::RSQRT);
    caps.allow_op(OpType::SQR);
    caps.allow_op(OpType::ABS);
    caps.allow_op(OpType::NEG);
    caps.allow_op(OpType::COS);
    caps.allow_op(OpType::SIN);
    caps.allow_op(OpType::CLAMP);
    caps.allow_op(OpType::SOFTPLUS);
    caps.allow_op(OpType::ADD_SCALAR);
    caps.allow_op(OpType::EW_SUB);
    caps.allow_op(OpType::EW_DIV);
    caps.allow_op(OpType::EW_MINMAX);
    caps.allow_op(OpType::REDUCE_MEAN);
    caps.allow_op(OpType::REDUCE_SUM);
    caps.allow_op(OpType::REDUCE_MAX);
    caps.allow_op(OpType::SOFTMAX);
    caps.allow_op(OpType::MATMUL);
    caps.allow_op(OpType::CONCAT);
    caps.allow_op(OpType::REPEAT);
    caps.allow_op(OpType::WHERE);
    caps.allow_op(OpType::CONV2D);
    caps.allow_op(OpType::GROUP_NORM);
    caps.allow_op(OpType::SPATIAL_2D);
    caps.allow_op(OpType::TOPK);
    caps.allow_op(OpType::MOE_DISPATCH);
    caps.allow_op(OpType::CONV3D);
    caps.allow_op(OpType::DEPTH_TO_SPACE_3D);
    caps.allow_op(OpType::CONV_TRANSPOSE_1D);
    caps.allow_op(OpType::SNAKE_BETA);
    caps.allow_op(OpType::APPLY_ROPE);
    caps.allow_op(OpType::ADALN_MODULATE);
    caps.fuse_qkv             = true;
    caps.fuse_parallel_linear = true;
    caps.fuse_gate_up_swiglu  = true;
    caps.fuse_gate_up_geglu   = true;
    caps.fuse_residual_norm   = true;
    caps.fuse_rope_cache      = true;
    caps.fuse_linear_residual = true;
    caps.fuse_elem_chain      = true;
    caps.fuse_moe_router_topk = true;
    caps.preferred_kv_dtype   = DType::F16;
    {
        // 底层算子目录：同一 dtype 的 GEMV / 32x64 分块 GEMM / 64x64 分块 GEMM 三档实现，由编译期实测择优
        const uint32_t lin   = kernel_op_class_bit(KernelOpClass::Linear) | kernel_op_class_bit(KernelOpClass::GateUp) |
                               kernel_op_class_bit(KernelOpClass::QKV);
        const uint32_t f32   = dtype_bit(DType::F32);
        const uint32_t f16   = dtype_bit(DType::F16) | dtype_bit(DType::BF16);
        const uint32_t q32   = dtype_bit(DType::Q8_0) | dtype_bit(DType::Q4_0) | dtype_bit(DType::Q5_0) |
                               dtype_bit(DType::IQ4_NL);
        const uint32_t qk    = dtype_bit(DType::Q4_K) | dtype_bit(DType::Q5_K) | dtype_bit(DType::Q6_K) |
                               dtype_bit(DType::Q2_K) | dtype_bit(DType::Q3_K) | dtype_bit(DType::IQ4_XS);
        auto& cat = caps.kernel_catalog;
        for (const char* id : {"wgpu.gemv", "wgpu.tile32x64"}) {
            cat.push_back(KernelVariantDesc{id, lin, f32, 1, INT_MAX, 4});
            cat.push_back(KernelVariantDesc{id, lin, f16, 1, INT_MAX, 8});
            cat.push_back(KernelVariantDesc{id, lin, q32, 1, INT_MAX, 32});
            cat.push_back(KernelVariantDesc{id, lin, qk, 1, INT_MAX, 256});
        }
        cat.push_back(KernelVariantDesc{"wgpu.tile64x64", lin, f32 | dtype_bit(DType::F16), 2, INT_MAX, 16});
        cat.push_back(KernelVariantDesc{"wgpu.tile64x64", lin, dtype_bit(DType::Q8_0), 2, INT_MAX, 32});
    }
    caps.fast_quant_mask    = dtype_bit(DType::F32)    | dtype_bit(DType::F16)  | dtype_bit(DType::BF16) |
                              dtype_bit(DType::Q8_0)   | dtype_bit(DType::Q4_0) | dtype_bit(DType::Q4_1) |
                              dtype_bit(DType::Q5_0)   | dtype_bit(DType::Q5_1) |
                              dtype_bit(DType::Q2_K)   | dtype_bit(DType::Q3_K) |
                              dtype_bit(DType::Q4_K)   | dtype_bit(DType::Q5_K) | dtype_bit(DType::Q6_K) |
                              dtype_bit(DType::IQ4_NL) | dtype_bit(DType::IQ4_XS);
    return caps;
}

HardwareSpec WgpuBackend::hardware_spec() const {
    HardwareSpec hw;
    hw.device_name         = impl_->name_str;
    hw.peak_bw_gbps        = 200.0;
    hw.sustained_bw_gbps   = 150.0;
    hw.peak_compute_tflops = 10.0;
    hw.compute_units       = 16;
    hw.vram_bytes          = impl_->hal.limits().max_buffer_size;

    std::string detect_name = impl_->name_str;
#ifdef __APPLE__
    char brand[256] = {};
    size_t blen = sizeof(brand) - 1;
    if (sysctlbyname("machdep.cpu.brand_string", brand, &blen, nullptr, 0) == 0 && brand[0] != '\0') {
        detect_name = std::string(brand) + " " + impl_->name_str;
    }
    uint64_t memsize = 0;
    size_t mlen = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &mlen, nullptr, 0) == 0 && memsize > 0) {
        hw.vram_bytes = std::max<size_t>(hw.vram_bytes, static_cast<size_t>((memsize * 3ULL) / 4ULL));
    }
#endif
    if (detect_name.find("Apple") != std::string::npos) {
        if (detect_name.find("M5 Max") != std::string::npos) {
            hw.peak_bw_gbps = 614.4; hw.sustained_bw_gbps = 553.6; hw.peak_compute_tflops = 128.0; hw.compute_units = 40;
        } else if (detect_name.find("M5 Pro") != std::string::npos) {
            hw.peak_bw_gbps = 307.2; hw.sustained_bw_gbps = 275.0; hw.peak_compute_tflops = 64.0;  hw.compute_units = 20;
        } else if (detect_name.find("M5") != std::string::npos) {
            hw.peak_bw_gbps = 153.6; hw.sustained_bw_gbps = 138.0; hw.peak_compute_tflops = 32.0;  hw.compute_units = 10;
        } else if (detect_name.find("M4 Max") != std::string::npos) {
            hw.peak_bw_gbps = 546.0; hw.sustained_bw_gbps = 490.0; hw.peak_compute_tflops = 56.0;  hw.compute_units = 40;
        } else if (detect_name.find("M4 Pro") != std::string::npos) {
            hw.peak_bw_gbps = 273.0; hw.sustained_bw_gbps = 245.0; hw.peak_compute_tflops = 28.0;  hw.compute_units = 20;
        } else if (detect_name.find("M4") != std::string::npos) {
            hw.peak_bw_gbps = 120.0; hw.sustained_bw_gbps = 108.0; hw.peak_compute_tflops = 14.0;  hw.compute_units = 10;
        } else if (detect_name.find("M3 Max") != std::string::npos) {
            hw.peak_bw_gbps = 400.0; hw.sustained_bw_gbps = 360.0; hw.peak_compute_tflops = 40.0;  hw.compute_units = 40;
        } else if (detect_name.find("M3 Pro") != std::string::npos) {
            hw.peak_bw_gbps = 150.0; hw.sustained_bw_gbps = 135.0; hw.peak_compute_tflops = 18.0;  hw.compute_units = 18;
        } else if (detect_name.find("M2 Ultra") != std::string::npos || detect_name.find("M1 Ultra") != std::string::npos) {
            hw.peak_bw_gbps = 800.0; hw.sustained_bw_gbps = 700.0; hw.peak_compute_tflops = 54.0;  hw.compute_units = 64;
        } else if (detect_name.find("Ultra") != std::string::npos) {
            hw.peak_bw_gbps = 800.0; hw.sustained_bw_gbps = 720.0; hw.peak_compute_tflops = 112.0; hw.compute_units = 64;
        } else if (detect_name.find("Max") != std::string::npos) {
            hw.peak_bw_gbps = 400.0; hw.sustained_bw_gbps = 360.0; hw.peak_compute_tflops = 40.0;  hw.compute_units = 32;
        } else if (detect_name.find("Pro") != std::string::npos) {
            hw.peak_bw_gbps = 200.0; hw.sustained_bw_gbps = 180.0; hw.peak_compute_tflops = 18.0;  hw.compute_units = 16;
        } else {
            hw.peak_bw_gbps = 150.0; hw.sustained_bw_gbps = 130.0; hw.peak_compute_tflops = 16.0;  hw.compute_units = 10;
        }
    }
    return hw;
}

bool WgpuBackend::load_parsed_model(const io::ParsedModel& parsed,
                                    ModelConfig&           out_cfg,
                                    VocabData&             out_vocab,
                                    TensorShapeMap&        out_weight_shapes) {
    if (!impl_->hal.is_ready()) return false;
    impl_->cfg = parsed.cfg;
    impl_->release_weights_and_opt();
    out_cfg   = parsed.cfg;
    out_vocab = parsed.vocab;
    out_weight_shapes.clear();

    for (const auto& t : parsed.tensors) {
        if (!impl_->upload_raw_tensor(t, out_weight_shapes)) {
            std::fprintf(stderr, "[llmoo/wgpu] Failed to upload tensor '%s'\n", t.name.c_str());
            impl_->release_weights_and_opt();
            return false;
        }
    }
    return impl_->hal.submit(false);
}

bool WgpuBackend::load_gguf(const char*     gguf_path,
                            int             max_ctx,
                            ModelConfig&    out_cfg,
                            VocabData&      out_vocab,
                            TensorShapeMap& out_weight_shapes) {
    if (!impl_->hal.is_ready() || !gguf_path) return false;
    impl_->release_weights_and_opt();
    impl_->release_caches();
    out_weight_shapes.clear();

    TensorShapeMap streamed_shapes;
    std::string err;
    auto on_tensor = [&](io::RawTensorData&& t) -> bool {
        return impl_->upload_raw_tensor(t, streamed_shapes);
    };
    if (!io::load_model_file_streaming(gguf_path, max_ctx, out_cfg, out_vocab, out_weight_shapes, on_tensor, &err)) {
        std::fprintf(stderr, "[llmoo/wgpu] Failed to load model '%s': %s\n", gguf_path, err.c_str());
        impl_->release_weights_and_opt();
        return false;
    }
    impl_->cfg = out_cfg;
    for (auto& [k, v] : streamed_shapes) {
        out_weight_shapes[k] = std::move(v);
    }
    return impl_->hal.submit(false);
}

bool WgpuBackend::load_pread_streaming(const io::PreadFn& pread,
                                       size_t             total_size,
                                       int                max_ctx,
                                       ModelConfig&       out_cfg,
                                       VocabData&         out_vocab,
                                       TensorShapeMap&    out_weight_shapes,
                                       const uint8_t*     tok_data,
                                       size_t             tok_size,
                                       const std::string& hint_path) {
    if (!impl_->hal.is_ready() || !pread || total_size == 0) return false;
    impl_->release_weights_and_opt();
    impl_->release_caches();
    out_weight_shapes.clear();

    TensorShapeMap streamed_shapes;
    std::string err;
    auto on_tensor = [&](io::RawTensorData&& t) -> bool {
        return impl_->upload_raw_tensor(t, streamed_shapes);
    };
    if (!io::load_model_pread_streaming(pread, total_size, max_ctx,
                                        out_cfg, out_vocab, out_weight_shapes,
                                        on_tensor, &err, tok_data, tok_size, hint_path)) {
        std::fprintf(stderr, "[llmoo/wgpu] Failed to stream model from pread: %s\n", err.c_str());
        impl_->release_weights_and_opt();
        return false;
    }
    impl_->cfg = out_cfg;
    for (auto& [k, v] : streamed_shapes) {
        out_weight_shapes[k] = std::move(v);
    }
    return impl_->hal.submit(false);
}

void WgpuBackend::set_max_weight_shard_bytes(size_t max_bytes) {
    impl_->max_weight_shard_bytes = std::max<size_t>(65536u, max_bytes);
}

size_t WgpuBackend::max_weight_shard_bytes() const noexcept {
    return impl_->effective_max_shard_bytes();
}

void WgpuBackend::set_stream_burst_size(int k) {
    impl_->stream_burst_override = std::max(0, k);
}

bool WgpuBackend::load_raw_tensors(const ModelConfig&                    cfg,
                                   const std::vector<WgpuRawTensorDesc>& tensors,
                                   TensorShapeMap&                       out_weight_shapes) {
    if (!impl_->hal.is_ready()) return false;
    impl_->cfg = cfg;
    impl_->release_weights_and_opt();
    out_weight_shapes.clear();

    for (const auto& td : tensors) {
        if (td.name.empty() || td.dims.empty() || (!td.data && td.nbytes > 0)) return false;
        int64_t numel64 = 1;
        for (int64_t d : td.dims) numel64 *= d;
        const size_t expected_bytes = (td.nbytes > 0)
                                          ? td.nbytes
                                          : dtype_nbytes(td.dtype, static_cast<size_t>(std::max<int64_t>(0, numel64)));
        io::RawTensorData rt;
        rt.name  = td.name;
        rt.dims  = td.dims;
        rt.dtype = td.dtype;
        if (expected_bytes > 0 && td.data) {
            rt.bytes.resize(expected_bytes);
            std::memcpy(rt.bytes.data(), td.data, expected_bytes);
        }
        if (!impl_->upload_raw_tensor(rt, out_weight_shapes)) return false;
    }
    return impl_->hal.submit(false);
}

bool WgpuBackend::read_all_weights_f32(
    std::vector<std::tuple<std::string, std::vector<int64_t>, std::vector<float>>>& out) const {
    out.clear();
    if (!impl_->hal.is_ready() || impl_->weight_order.empty()) return false;
    out.reserve(impl_->weight_order.size());

    std::vector<uint8_t>  raw_tmp;
    std::vector<uint32_t> sc_tmp;
    std::vector<uint32_t> bi_tmp;
    std::vector<float>    sh_vals;

    auto read_slice = [&](const GpuWeight& gw, int rows, size_t qs_bytes,
                          BufferHandle buf, BufferHandle sc_buf, BufferHandle bi_buf,
                          std::vector<float>& dst) -> bool {
        const size_t slice_numel = static_cast<size_t>(rows) * static_cast<size_t>(gw.cols);
        dst.resize(slice_numel);
        if (slice_numel == 0) return true;
        if (gw.is_mlx_affine) {
            const size_t n_sc_u32 = static_cast<size_t>(rows) * static_cast<size_t>(gw.row_scale_u32);
            raw_tmp.resize(qs_bytes);
            sc_tmp.resize(n_sc_u32);
            bi_tmp.resize(n_sc_u32);
            if ((qs_bytes > 0 && !impl_->hal.read_buffer(buf, raw_tmp.data(), qs_bytes, 0)) ||
                (n_sc_u32 > 0 && !impl_->hal.read_buffer(sc_buf, sc_tmp.data(), n_sc_u32 * sizeof(uint32_t), 0)) ||
                (n_sc_u32 > 0 && !impl_->hal.read_buffer(bi_buf, bi_tmp.data(), n_sc_u32 * sizeof(uint32_t), 0))) {
                return false;
            }
            return dequantize_mlx_affine_host_to_f32(rows, gw.cols, gw.mlx_bits, gw.mlx_group_size,
                                                     gw.row_scale_u32, gw.mlx_scale_is_bf16,
                                                     reinterpret_cast<const uint32_t*>(raw_tmp.data()),
                                                     sc_tmp.data(), bi_tmp.data(), dst);
        }
        if (gw.is_split_quant) {
            const size_t n_sc_u32 = static_cast<size_t>(rows) * static_cast<size_t>(gw.row_scale_u32);
            raw_tmp.resize(qs_bytes);
            sc_tmp.resize(n_sc_u32);
            if ((qs_bytes > 0 && !impl_->hal.read_buffer(buf, raw_tmp.data(), qs_bytes, 0)) ||
                (n_sc_u32 > 0 && !impl_->hal.read_buffer(sc_buf, sc_tmp.data(), n_sc_u32 * sizeof(uint32_t), 0))) {
                return false;
            }
            return dequantize_split_quant_host_to_f32(gw.dtype, rows, gw.cols, gw.row_scale_u32,
                                                      raw_tmp.data(), sc_tmp.data(), dst);
        }
        if (gw.dtype == DType::F32) {
            return impl_->hal.read_buffer(buf, dst.data(), slice_numel * sizeof(float), 0);
        }
        raw_tmp.resize(qs_bytes);
        if (qs_bytes > 0 && !impl_->hal.read_buffer(buf, raw_tmp.data(), qs_bytes, 0)) {
            return false;
        }
        return dequantize_host_to_f32(gw.dtype, raw_tmp.data(), slice_numel, dst);
    };

    for (const auto& wname : impl_->weight_order) {
        auto it = impl_->weights.find(wname);
        if (it == impl_->weights.end()) return false;
        const auto& gw = it->second;
        std::vector<float> vals(gw.numel, 0.0f);
        if (gw.shards.empty()) {
            const size_t qb = (gw.is_mlx_affine || gw.is_split_quant) ? gw.qs_bytes : gw.raw_bytes;
            if (!read_slice(gw, gw.rows, qb, gw.buf, gw.scales_buf, gw.biases_buf, vals)) {
                return false;
            }
        } else {
            for (const auto& sh : gw.shards) {
                if (!read_slice(gw, sh.rows, sh.qs_bytes, sh.buf, sh.scales_buf, sh.biases_buf, sh_vals)) {
                    return false;
                }
                const size_t dst_off = static_cast<size_t>(sh.row_start) * static_cast<size_t>(gw.cols);
                if (!sh_vals.empty()) {
                    std::memcpy(vals.data() + dst_off, sh_vals.data(), sh_vals.size() * sizeof(float));
                }
            }
        }
        out.emplace_back(gw.name, gw.dims, std::move(vals));
    }
    return true;
}

bool WgpuBackend::init_empty(const ModelConfig&            cfg,
                             const std::vector<ParamSpec>& params,
                             uint64_t                      seed,
                             TensorShapeMap&               out_weight_shapes) {
    if (!impl_->hal.is_ready()) return false;
    impl_->cfg = cfg;
    impl_->release_weights_and_opt();
    out_weight_shapes.clear();

    std::mt19937_64 rng(seed);
    std::vector<float> host_data;

    for (const auto& p : params) {
        GpuWeight gw;
        gw.name  = p.name;
        gw.dims  = p.shape;
        gw.dtype = DType::F32;

        if (p.shape.size() == 1) {
            gw.cols = static_cast<int>(p.shape[0]);
            gw.rows = 1;
        } else if (p.shape.size() == 2) {
            gw.cols = static_cast<int>(p.shape[0]);
            gw.rows = static_cast<int>(p.shape[1]);
        } else if (p.shape.size() == 3) {
            gw.cols = static_cast<int>(p.shape[0] * p.shape[1]);
            gw.rows = static_cast<int>(p.shape[2]);
        } else if (p.shape.size() == 4) {
            gw.cols = static_cast<int>(p.shape[0] * p.shape[1] * p.shape[2]);
            gw.rows = static_cast<int>(p.shape[3]);
        } else {
            return false;
        }

        gw.numel     = static_cast<size_t>(gw.rows) * static_cast<size_t>(gw.cols);
        gw.raw_bytes = gw.numel * sizeof(float);
        host_data.assign(gw.numel, 0.0f);

        const float fan_in  = static_cast<float>(std::max(1, gw.cols));
        const float fan_out = static_cast<float>(std::max(1, gw.rows));
        if (p.init == InitType::HeNormal) {
            std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f / fan_in));
            for (float& v : host_data) v = dist(rng);
        } else if (p.init == InitType::HeUniform) {
            const float lim = std::sqrt(6.0f / fan_in);
            std::uniform_real_distribution<float> dist(-lim, lim);
            for (float& v : host_data) v = dist(rng);
        } else if (p.init == InitType::XavierUniform) {
            const float lim = std::sqrt(6.0f / (fan_in + fan_out));
            std::uniform_real_distribution<float> dist(-lim, lim);
            for (float& v : host_data) v = dist(rng);
        } else if (p.init == InitType::XavierNormal) {
            std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f / (fan_in + fan_out)));
            for (float& v : host_data) v = dist(rng);
        } else if (p.init == InitType::Ones) {
            std::fill(host_data.begin(), host_data.end(), 1.0f);
        } else if (p.init == InitType::Normal) {
            std::normal_distribution<float> dist(0.0f, 0.02f);
            for (float& v : host_data) v = dist(rng);
        } else if (p.init == InitType::Uniform) {
            std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
            for (float& v : host_data) v = dist(rng);
        }

        gw.qs_bytes = gw.raw_bytes;
        gw.buf = impl_->hal.create_buffer(align_up_16(std::max<size_t>(16u, gw.raw_bytes)), wgpu_hal::BUF_DEFAULT, p.name.c_str());
        if (!gw.buf.valid() || (gw.raw_bytes > 0 && !impl_->hal.write_buffer(gw.buf, host_data.data(), gw.raw_bytes, 0))) {
            return false;
        }

        out_weight_shapes[p.name] = TensorShape{p.shape, DType::F32, gw.raw_bytes};
        impl_->weight_order.push_back(p.name);
        impl_->weights[p.name] = std::move(gw);
    }
    return true;
}

bool WgpuBackend::init_caches(const CompiledIR& compiled) {
    if (!impl_->hal.is_ready()) return false;
    impl_->release_caches();

    // Verify all attention ops support F16 KV cache (head_dim <= 256 && head_dim % 4 == 0)
    bool attn_f16_ok = true;
    for (size_t i = 0; i < compiled.ir.ops.size() && i < compiled.op_shapes.size(); ++i) {
        const auto op = compiled.ir.ops[i].op;
        if (op == OpType::GQA_ATTENTION || op == OpType::BIDIR_ATTENTION || op == OpType::CROSS_ATTENTION) {
            const int hd = compiled.op_shapes[i].head_dim;
            if (hd > 0 && (hd > 256 || (hd & 3) != 0)) {
                attn_f16_ok = false;
                break;
            }
        }
    }

    for (const auto& spec : compiled.caches) {
        GpuCacheBank bank;
        bank.spec = spec;
        const bool use_f16 = attn_f16_ok &&
                             (spec.mode == CacheMode::Append || spec.mode == CacheMode::Ring) &&
                             (spec.dtype != DType::F32) &&
                             spec.feature_dim >= 4 &&
                             ((spec.feature_dim & 3) == 0);
        bank.is_f16 = use_f16;
        const size_t elem_bytes  = use_f16 ? 2u : 4u;
        const size_t layer_bytes = align_up_16(std::max<size_t>(
            16u, static_cast<size_t>(spec.length) * static_cast<size_t>(spec.feature_dim) * elem_bytes));
        bank.layers.resize(static_cast<size_t>(spec.n_layers));
        bank.filled.assign(static_cast<size_t>(spec.n_layers), 0);
        for (int l = 0; l < spec.n_layers; ++l) {
            bank.layers[static_cast<size_t>(l)] =
                impl_->hal.create_buffer(layer_bytes, wgpu_hal::BUF_DEFAULT, spec.name.c_str());
            if (!bank.layers[static_cast<size_t>(l)].valid()) return false;
            impl_->hal.clear_buffer(bank.layers[static_cast<size_t>(l)]);
        }
        impl_->caches.emplace(spec.name, std::move(bank));
    }
    impl_->prewarm_pipelines(compiled);
    return impl_->hal.submit(false);
}

void WgpuBackend::reset_caches() {
    for (auto& [_, bank] : impl_->caches) {
        for (auto& b : bank.layers) impl_->hal.clear_buffer(b);
        std::fill(bank.filled.begin(), bank.filled.end(), 0);
    }
    impl_->hal.submit(false);
}

void WgpuBackend::truncate_caches(int n_past) {
    for (auto& [_, bank] : impl_->caches) {
        for (auto& f : bank.filled) f = std::min(f, std::max(0, n_past));
    }
}

bool WgpuBackend::execute(const CompiledIR&           compiled,
                          const std::vector<int32_t>& tokens,
                          int                         n_past,
                          std::vector<float>&         out_logits) {
    impl_->hal.clear_error();
    GpuTensor logits_t;
    if (!impl_->execute_tokens_internal(compiled, tokens, n_past, logits_t)) {
        impl_->scratch.release_all();
        return false;
    }

    const int    cols      = logits_t.cols;
    const size_t row_bytes = static_cast<size_t>(cols) * sizeof(float);
    const size_t last_off  = static_cast<size_t>(logits_t.rows - 1) * row_bytes;
    out_logits.resize(static_cast<size_t>(cols));
    const bool ok = impl_->hal.read_buffer(logits_t.buf, out_logits.data(), row_bytes, last_off);
    impl_->scratch.release_all();
    return ok && !impl_->hal.has_error();
}

bool WgpuBackend::execute_greedy(const CompiledIR&           compiled,
                                 const std::vector<int32_t>& tokens,
                                 int                         n_past,
                                 int32_t&                    out_next_token) {
    impl_->hal.clear_error();
    GpuTensor logits_t;
    if (!impl_->execute_tokens_internal(compiled, tokens, n_past, logits_t)) {
        impl_->scratch.release_all();
        return false;
    }
    const uint32_t off = static_cast<uint32_t>((logits_t.rows - 1) * logits_t.cols);
    const uint32_t len = static_cast<uint32_t>(logits_t.cols);
    impl_->dispatch_argmax(logits_t.buf, off, len, impl_->d_argmax);
    int32_t best = 0;
    const bool ok = impl_->hal.read_buffer(impl_->d_argmax, &best, sizeof(int32_t), 0);
    impl_->scratch.release_all();
    if (!ok || impl_->hal.has_error()) return false;
    out_next_token = best;
    return true;
}

bool WgpuBackend::decode_greedy_steps(const CompiledIR&     compiled,
                                      int32_t               first_token,
                                      int                   n_past,
                                      int                   n_steps,
                                      int                   eos_id,
                                      int                   bos_id,
                                      bool                  stop_on_eos,
                                      std::vector<int32_t>& out_tokens) {
    if (n_steps <= 0) {
        out_tokens.clear();
        return true;
    }
    if (stop_on_eos || n_steps == 1 || !impl_->hal.is_ready()) {
        return Backend::decode_greedy_steps(compiled, first_token, n_past, n_steps,
                                            eos_id, bos_id, stop_on_eos, out_tokens);
    }

    // Zero-inter-token-sync GPU-chained greedy decode:
    // Each step copies d_argmax -> d_tokens & d_gen_tokens[s] on GPU and async-submits
    // (100% WGPUBindGroup cache hit rate, zero CPU-GPU stall between steps, 1 tiny readback at end).
    impl_->hal.clear_error();
    const size_t gen_bytes = static_cast<size_t>(n_steps) * sizeof(int32_t);
    impl_->ensure_buf(impl_->d_tokens, sizeof(int32_t), "llmoo_tokens");
    impl_->ensure_buf(impl_->d_gen_tokens, gen_bytes, "llmoo_gen_tokens");
    if (!impl_->hal.write_buffer(impl_->d_tokens, &first_token, sizeof(int32_t), 0)) {
        return false;
    }

    for (int s = 0; s < n_steps; ++s) {
        Impl::ExecCtx ctx;
        ctx.batch      = 1;
        ctx.n_past     = n_past + s;
        ctx.tokens_buf = impl_->d_tokens;
        ctx.n_tokens   = 1;
        ctx.compiled   = &compiled;

        impl_->execute_compiled_plan(compiled, ctx, -1);

        auto it = ctx.slots.find("logits");
        if (it == ctx.slots.end() || it->second.rows <= 0 || it->second.cols <= 0) {
            impl_->scratch.release_all();
            return false;
        }
        const GpuTensor& lt = it->second;
        const uint32_t off  = static_cast<uint32_t>((lt.rows - 1) * lt.cols);
        const uint32_t len  = static_cast<uint32_t>(lt.cols);
        impl_->dispatch_argmax(lt.buf, off, len, impl_->d_argmax);
        impl_->hal.copy_buffer(impl_->d_argmax, 0, impl_->d_gen_tokens,
                               static_cast<size_t>(s) * sizeof(int32_t), sizeof(int32_t));
        if (s + 1 < n_steps) {
            impl_->hal.copy_buffer(impl_->d_argmax, 0, impl_->d_tokens, 0, sizeof(int32_t));
            impl_->hal.submit(false);
        }
        impl_->scratch.release_all();
    }

    out_tokens.resize(static_cast<size_t>(n_steps));
    const bool ok = impl_->hal.read_buffer(impl_->d_gen_tokens, out_tokens.data(), gen_bytes, 0);
    return ok && !impl_->hal.has_error();
}

bool WgpuBackend::decode_greedy_steps_stream(const CompiledIR&                   compiled,
                                             int32_t                             first_token,
                                             int                                 n_past,
                                             int                                 n_steps,
                                             int                                 eos_id,
                                             int                                 bos_id,
                                             bool                                stop_on_eos,
                                             const std::function<bool(int32_t)>& on_token) {
    if (n_steps <= 0) return true;
    if (!impl_->hal.is_ready()) return false;

    int burst_k = impl_->stream_burst_override;
    if (burst_k <= 0) {
#ifdef __EMSCRIPTEN__
        burst_k = 3;
#else
        burst_k = 1;
#endif
    }

    auto is_eos_tok = [&](int32_t tid) {
        if (tid == eos_id || tid == bos_id) return true;
        for (int32_t e : compiled.eos_ids) {
            if (tid == e) return true;
        }
        return false;
    };

    if (burst_k <= 1) {
        // Native 1-token GPU argmax stream (zero over-generation, lowest latency)
        int32_t cur = first_token;
        for (int s = 0; s < n_steps; ++s) {
            if (!execute_greedy(compiled, {cur}, n_past + s, cur)) return false;
            if (stop_on_eos && is_eos_tok(cur)) break;
            if (on_token && !on_token(cur)) break;
        }
        return true;
    }

    // Browser WASM / configured burst mode:
    // K=1 for first 2 steps (instant TTFT), then K=burst_k GPU-chained steps per read_buffer!
    impl_->hal.clear_error();
    impl_->ensure_buf(impl_->d_tokens, sizeof(int32_t), "llmoo_tokens");
    impl_->ensure_buf(impl_->d_gen_tokens, static_cast<size_t>(burst_k) * sizeof(int32_t), "llmoo_gen_tokens");

    int32_t cur = first_token;
    std::vector<int32_t> burst_tokens(static_cast<size_t>(burst_k), 0);
    int s = 0;
    while (s < n_steps) {
        const int B = (s < 2) ? 1 : std::min(burst_k, n_steps - s);
        if (B == 1) {
            if (!execute_greedy(compiled, {cur}, n_past + s, cur)) return false;
            if (stop_on_eos && is_eos_tok(cur)) break;
            if (on_token && !on_token(cur)) break;
            s += 1;
            continue;
        }

        if (!impl_->hal.write_buffer(impl_->d_tokens, &cur, sizeof(int32_t), 0)) {
            return false;
        }
        for (int j = 0; j < B; ++j) {
            Impl::ExecCtx ctx;
            ctx.batch      = 1;
            ctx.n_past     = n_past + s + j;
            ctx.tokens_buf = impl_->d_tokens;
            ctx.n_tokens   = 1;
            ctx.compiled   = &compiled;

            impl_->execute_compiled_plan(compiled, ctx, -1);

            auto it = ctx.slots.find("logits");
            if (it == ctx.slots.end() || it->second.rows <= 0 || it->second.cols <= 0) {
                impl_->scratch.release_all();
                return false;
            }
            const GpuTensor& lt = it->second;
            const uint32_t off  = static_cast<uint32_t>((lt.rows - 1) * lt.cols);
            const uint32_t len  = static_cast<uint32_t>(lt.cols);
            impl_->dispatch_argmax(lt.buf, off, len, impl_->d_argmax);
            impl_->hal.copy_buffer(impl_->d_argmax, 0, impl_->d_gen_tokens,
                                   static_cast<size_t>(j) * sizeof(int32_t), sizeof(int32_t));
            if (j + 1 < B) {
                impl_->hal.copy_buffer(impl_->d_argmax, 0, impl_->d_tokens, 0, sizeof(int32_t));
                impl_->hal.submit(false);
            }
            impl_->scratch.release_all();
        }

        const size_t read_bytes = static_cast<size_t>(B) * sizeof(int32_t);
        if (!impl_->hal.read_buffer(impl_->d_gen_tokens, burst_tokens.data(), read_bytes, 0) ||
            impl_->hal.has_error()) {
            return false;
        }

        bool stopped = false;
        for (int j = 0; j < B; ++j) {
            const int32_t tok = burst_tokens[static_cast<size_t>(j)];
            cur = tok;
            const bool is_eos = stop_on_eos && is_eos_tok(tok);
            if (is_eos || (on_token && !on_token(tok))) {
                if (j + 1 < B) {
                    truncate_caches(n_past + s + j + 1);
                }
                stopped = true;
                break;
            }
        }
        if (stopped) break;
        s += B;
    }
    return true;
}

bool WgpuBackend::execute_ragged_paged(const CompiledIR&          compiled,
                                       const RaggedBatchEnvelope& env,
                                       PagedKvPool&               pool,
                                       std::vector<float>&        out_seq_last_logits) {
    if (!impl_->hal.is_ready()) return false;
    const int B = static_cast<int>(env.cu_seqlens.size()) - 1;
    const int T = static_cast<int>(env.tokens_flat.size());
    if (B <= 0 || T <= 0) return false;
    if (static_cast<int>(env.pos_ids.size()) != T ||
        static_cast<int>(env.seq_ids.size()) != T ||
        static_cast<int>(env.context_lens.size()) != B ||
        env.cu_seqlens.back() != T) {
        return false;
    }

    impl_->hal.clear_error();
    auto& paged_state = impl_->ensure_paged_pool(pool);

    int max_pages_per_seq = 1;
    for (const auto& pt : env.page_tables) {
        max_pages_per_seq = std::max(max_pages_per_seq, static_cast<int>(pt.size()));
    }
    std::vector<int32_t> pt_flat(static_cast<size_t>(B) * static_cast<size_t>(max_pages_per_seq), 0);
    for (int b = 0; b < B && b < static_cast<int>(env.page_tables.size()); ++b) {
        const auto& pt = env.page_tables[static_cast<size_t>(b)];
        for (size_t p = 0; p < pt.size(); ++p) {
            pt_flat[static_cast<size_t>(b) * static_cast<size_t>(max_pages_per_seq) + p] = static_cast<int32_t>(pt[p]);
        }
    }

    std::vector<int32_t> state_slots_vec(static_cast<size_t>(B), 0);
    for (int b = 0; b < B; ++b) {
        state_slots_vec[static_cast<size_t>(b)] =
            (b < static_cast<int>(env.state_slots.size())) ? env.state_slots[static_cast<size_t>(b)] : b;
    }

    int max_k_steps = 1;
    for (int pos : env.pos_ids) max_k_steps = std::max(max_k_steps, pos + 1);

    impl_->ensure_buf(impl_->d_tokens,      static_cast<size_t>(T) * sizeof(int32_t), "llmoo_rag_toks");
    impl_->ensure_buf(impl_->d_pos_ids,     static_cast<size_t>(T) * sizeof(int32_t), "llmoo_rag_pos");
    impl_->ensure_buf(impl_->d_seq_ids,     static_cast<size_t>(T) * sizeof(int32_t), "llmoo_rag_seq");
    impl_->ensure_buf(impl_->d_page_table,  pt_flat.size() * sizeof(int32_t),         "llmoo_rag_pt");
    impl_->ensure_buf(impl_->d_cu_seqlens,  env.cu_seqlens.size() * sizeof(int32_t),  "llmoo_rag_cu");
    impl_->ensure_buf(impl_->d_state_slots, state_slots_vec.size() * sizeof(int32_t), "llmoo_rag_slots");

    if (!impl_->hal.write_buffer(impl_->d_tokens,      env.tokens_flat.data(),   static_cast<size_t>(T) * sizeof(int32_t), 0) ||
        !impl_->hal.write_buffer(impl_->d_pos_ids,     env.pos_ids.data(),       static_cast<size_t>(T) * sizeof(int32_t), 0) ||
        !impl_->hal.write_buffer(impl_->d_seq_ids,     env.seq_ids.data(),       static_cast<size_t>(T) * sizeof(int32_t), 0) ||
        !impl_->hal.write_buffer(impl_->d_page_table,  pt_flat.data(),           pt_flat.size() * sizeof(int32_t), 0) ||
        !impl_->hal.write_buffer(impl_->d_cu_seqlens,  env.cu_seqlens.data(),    env.cu_seqlens.size() * sizeof(int32_t), 0) ||
        !impl_->hal.write_buffer(impl_->d_state_slots, state_slots_vec.data(),   state_slots_vec.size() * sizeof(int32_t), 0)) {
        return false;
    }

    Impl::ExecCtx ctx;
    ctx.batch             = T;
    ctx.n_past            = 0;
    ctx.tokens_buf        = impl_->d_tokens;
    ctx.n_tokens          = T;
    ctx.compiled          = &compiled;
    ctx.ragged_env        = &env;
    ctx.paged_pool        = &pool;
    ctx.paged_state       = &paged_state;
    ctx.pos_ids_buf       = impl_->d_pos_ids;
    ctx.seq_ids_buf       = impl_->d_seq_ids;
    ctx.page_table_buf    = impl_->d_page_table;
    ctx.cu_seqlens_buf    = impl_->d_cu_seqlens;
    ctx.state_slots_buf   = impl_->d_state_slots;
    ctx.max_pages_per_seq = max_pages_per_seq;
    ctx.max_k_steps       = max_k_steps;

    // All is_cross_token == false ops execute directly on flattened [T_total, D] with ZERO duplication!
    impl_->execute_compiled_plan(compiled, ctx, -1);

    auto lit = ctx.slots.find("logits");
    if (lit == ctx.slots.end() || lit->second.rows < T || lit->second.cols <= 0) {
        impl_->scratch.release_all();
        return false;
    }

    const int V = lit->second.cols;
    std::vector<float> all_logits(static_cast<size_t>(T) * static_cast<size_t>(V), 0.0f);
    bool ok = impl_->hal.read_buffer(lit->second.buf, all_logits.data(), all_logits.size() * sizeof(float), 0);

    // Sync isolated SlotState buffers back to PagedKvPool host mirror for inspectability
    if (ok) {
        for (const auto& [name, wb] : paged_state.slot_banks) {
            if (auto* host_sb = pool.find_slot_bank(name)) {
                const size_t stride_elems = static_cast<size_t>(wb.state_len) * static_cast<size_t>(wb.feature_dim);
                const size_t stride_bytes = stride_elems * sizeof(float);
                for (int l = 0; l < static_cast<int>(wb.layers.size()) && l < host_sb->n_layers; ++l) {
                    for (int b = 0; b < B; ++b) {
                        const int32_t slot = state_slots_vec[static_cast<size_t>(b)];
                        if (slot < 0 || slot >= host_sb->max_concurrent_seqs) continue;
                        const size_t off_elems = static_cast<size_t>(slot) * stride_elems;
                        ok = ok && impl_->hal.read_buffer(
                            wb.layers[static_cast<size_t>(l)],
                            host_sb->layers[static_cast<size_t>(l)].data() + off_elems,
                            stride_bytes, off_elems * sizeof(float));
                    }
                }
            }
        }
    }

    impl_->scratch.release_all();
    if (!ok || impl_->hal.has_error()) return false;

    out_seq_last_logits.assign(static_cast<size_t>(B) * static_cast<size_t>(V), 0.0f);
    for (int b = 0; b < B; ++b) {
        const int last_t = env.cu_seqlens[static_cast<size_t>(b + 1)] - 1;
        std::copy_n(all_logits.data() + static_cast<size_t>(last_t) * static_cast<size_t>(V),
                    V, out_seq_last_logits.data() + static_cast<size_t>(b) * static_cast<size_t>(V));
    }
    return true;
}

bool WgpuBackend::forward_batch(const CompiledIR&         compiled,
                                const std::vector<float>& inputs,
                                int                       batch_size,
                                std::vector<float>&       out_logits) {
    if (!impl_->hal.is_ready() || batch_size <= 0) return false;
    const int in_dim = impl_->resolve_input_dim(compiled);
    if (in_dim <= 0) return false;
    const size_t in_bytes = static_cast<size_t>(batch_size) * static_cast<size_t>(in_dim) * sizeof(float);
    if (inputs.size() * sizeof(float) < in_bytes) return false;

    impl_->hal.clear_error();
    impl_->ensure_buf(impl_->d_inputs, in_bytes, "llmoo_inputs");
    if (!impl_->hal.write_buffer(impl_->d_inputs, inputs.data(), in_bytes, 0)) return false;

    Impl::ExecCtx ctx;
    ctx.batch    = batch_size;
    ctx.compiled = &compiled;
    ctx.slots["inputs"] = GpuTensor{in_dim, batch_size, impl_->d_inputs, false, 0};

    impl_->execute_compiled_plan(compiled, ctx, -1);

    auto it = ctx.slots.find("logits");
    if (it == ctx.slots.end()) {
        impl_->scratch.release_all();
        return false;
    }
    const auto& lt = it->second;
    out_logits.resize(lt.numel());
    const bool ok = impl_->hal.read_buffer(lt.buf, out_logits.data(), lt.numel() * sizeof(float), 0);
    impl_->scratch.release_all();
    return ok && !impl_->hal.has_error();
}

bool WgpuBackend::train_step(const CompiledIR&           compiled,
                             const std::vector<float>&   inputs,
                             const std::vector<int32_t>& labels,
                             int                         batch_size,
                             const TrainConfig&          train_cfg,
                             TrainMetrics&               out_metrics) {
    if (!impl_->hal.is_ready() || batch_size <= 0) return false;
    if (static_cast<int>(labels.size()) < batch_size) return false;
    const int in_dim = impl_->resolve_input_dim(compiled);
    if (in_dim <= 0) return false;

    const size_t in_bytes  = static_cast<size_t>(batch_size) * static_cast<size_t>(in_dim) * sizeof(float);
    const size_t lbl_bytes = static_cast<size_t>(batch_size) * sizeof(int32_t);
    if (inputs.size() * sizeof(float) < in_bytes) return false;

    impl_->hal.clear_error();
    impl_->ensure_buf(impl_->d_inputs, in_bytes, "llmoo_train_in");
    impl_->ensure_buf(impl_->d_labels, lbl_bytes, "llmoo_train_lbl");
    impl_->ensure_buf(impl_->d_losses, static_cast<size_t>(batch_size) * sizeof(float), "llmoo_train_loss");
    impl_->ensure_buf(impl_->d_corrects, static_cast<size_t>(batch_size) * sizeof(uint32_t), "llmoo_train_corr");

    if (!impl_->hal.write_buffer(impl_->d_inputs, inputs.data(), in_bytes, 0)) return false;
    if (!impl_->hal.write_buffer(impl_->d_labels, labels.data(), lbl_bytes, 0)) return false;

    // 1. Forward pass on GPU saving op inputs for backward
    Impl::ExecCtx ctx;
    ctx.batch       = batch_size;
    ctx.is_training = true;
    ctx.compiled    = &compiled;
    ctx.slots["inputs"] = GpuTensor{in_dim, batch_size, impl_->d_inputs, false, 0};

    std::vector<Impl::SavedOpInputs> saved(compiled.ir.ops.size());
    for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
        const auto& node = compiled.ir.ops[i];
        ctx.op_idx = i;
        if (!node.in0.empty() && ctx.slots.count(node.in0)) saved[i].in0 = ctx.slots.at(node.in0);
        if (!node.in1.empty() && ctx.slots.count(node.in1)) saved[i].in1 = ctx.slots.at(node.in1);
        if (!node.in2.empty() && ctx.slots.count(node.in2)) saved[i].in2 = ctx.slots.at(node.in2);
        dispatch_op(*impl_, node, ctx);
        if (!node.out.empty() && ctx.slots.count(node.out)) saved[i].out = ctx.slots.at(node.out);
    }

    auto lit = ctx.slots.find("logits");
    if (lit == ctx.slots.end()) {
        impl_->scratch.release_all();
        return false;
    }
    const GpuTensor& logits = lit->second;
    const uint32_t rows = static_cast<uint32_t>(logits.rows);
    const uint32_t cols = static_cast<uint32_t>(logits.cols);

    int valid_cnt = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        if (labels[r] >= 0 && static_cast<uint32_t>(labels[r]) < cols) ++valid_cnt;
    }
    const float inv_scale = (valid_cnt > 0) ? (1.0f / static_cast<float>(valid_cnt)) : 0.0f;

    // 2. Softmax + Cross-Entropy forward & dLogits on GPU
    GpuTensor dlogits = impl_->alloc_tensor(logits.cols, logits.rows);
    const uint32_t gx = std::min<uint32_t>(rows, 32768u);
    const uint32_t gy = div_ceil_u32(rows, gx);
    CeParams cep{rows, cols, inv_scale, -1, gx, 0u, 0u, 0u};
    impl_->hal.dispatch(impl_->pipe("cross_entropy_fwd_bwd", wgpu_shaders::kCrossEntropyFwdBwd),
                        {logits.buf, impl_->d_labels, dlogits.buf, impl_->d_losses, impl_->d_corrects},
                        &cep, sizeof(cep), gx, gy, 1u);

    // 3. Full GPU backward + AdamW/SGD update (all batched in same submission!)
    if (!impl_->run_backward_and_optimize(compiled, saved, dlogits, BufferHandle{}, 0, train_cfg, 0.0f)) {
        impl_->scratch.release_all();
        return false;
    }

    // 4. Single batched GPU flush + tiny loss/correct readback
    std::vector<float>    h_losses(rows, 0.0f);
    std::vector<uint32_t> h_corrs(rows, 0u);
    const bool ok1 = impl_->hal.read_buffer(impl_->d_losses, h_losses.data(), rows * sizeof(float), 0);
    const bool ok2 = impl_->hal.read_buffer(impl_->d_corrects, h_corrs.data(), rows * sizeof(uint32_t), 0);
    impl_->scratch.release_all();
    if (!ok1 || !ok2 || impl_->hal.has_error()) return false;

    double sum_loss = 0.0;
    int    correct  = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        sum_loss += static_cast<double>(h_losses[r]);
        correct  += static_cast<int>(h_corrs[r]);
    }
    out_metrics.total    = valid_cnt;
    out_metrics.correct  = correct;
    out_metrics.loss     = (valid_cnt > 0) ? (sum_loss / static_cast<double>(valid_cnt)) : 0.0;
    out_metrics.accuracy = (valid_cnt > 0) ? (static_cast<double>(correct) / static_cast<double>(valid_cnt)) : 0.0;
    return true;
}

bool WgpuBackend::execute_subgraph(const CompiledIR&                                          compiled,
                                   int                                                        op_begin,
                                   int                                                        op_end,
                                   const std::vector<int32_t>&                                tokens,
                                   int                                                        n_past,
                                   const std::unordered_map<std::string, std::vector<float>>& in_slots,
                                   std::unordered_map<std::string, std::vector<float>>&       out_slots) {
    const int total_ops = static_cast<int>(compiled.ir.ops.size());
    if (!impl_->hal.is_ready() || op_begin < 0 || op_end > total_ops || op_begin >= op_end) return false;
    impl_->hal.clear_error();

    Impl::ExecCtx ctx;
    ctx.n_past   = n_past;
    ctx.compiled = &compiled;
    Impl::Grid3D init_grid{};
    if (auto bit = in_slots.find("__batch_size"); bit != in_slots.end() && !bit->second.empty()) {
        ctx.num_batches = std::max(1, static_cast<int>(std::lround(bit->second[0])));
    }
    if (auto git = in_slots.find("__grid_thw"); git != in_slots.end() && git->second.size() >= 3u) {
        init_grid.t = std::max(1, static_cast<int>(std::lround(git->second[0])));
        init_grid.h = std::max(1, static_cast<int>(std::lround(git->second[1])));
        init_grid.w = std::max(1, static_cast<int>(std::lround(git->second[2])));
    }
    if (!tokens.empty()) {
        const size_t tb = tokens.size() * sizeof(int32_t);
        impl_->ensure_buf(impl_->d_tokens, tb, "llmoo_sub_tokens");
        if (!impl_->hal.write_buffer(impl_->d_tokens, tokens.data(), tb, 0)) return false;
        ctx.tokens_buf = impl_->d_tokens;
        ctx.n_tokens   = static_cast<int>(tokens.size());
        ctx.batch      = ctx.n_tokens;
    }

    const std::string first_param = (!compiled.ir.input_param_names.empty() &&
                                     compiled.ir.input_param_names[0] != "inputs")
                                        ? compiled.ir.input_param_names[0]
                                        : std::string();
    for (const auto& [sn, vec] : in_slots) {
        if (sn == "__batch_size" || sn == "__cross_attn_valid_lens" || sn == "__grid_thw" || vec.empty()) continue;
        std::string mapped = (!first_param.empty() && sn == first_param && !in_slots.count("inputs")) ? "inputs" : sn;
        int feat = 0;
        if (auto dit = compiled.slot_feature_dims.find(mapped); dit != compiled.slot_feature_dims.end()) feat = dit->second;
        else if (auto dit2 = compiled.slot_feature_dims.find(sn); dit2 != compiled.slot_feature_dims.end()) feat = dit2->second;
        else if (auto idit = compiled.ir.input_slot_dims.find(sn); idit != compiled.ir.input_slot_dims.end()) feat = idit->second;
        if (feat <= 0) feat = static_cast<int>(vec.size());
        const int rows = std::max(1, static_cast<int>(vec.size() / static_cast<size_t>(feat)));
        GpuTensor gt = impl_->alloc_tensor(feat, rows);
        if (!impl_->hal.write_buffer(gt.buf, vec.data(), vec.size() * sizeof(float), 0)) {
            impl_->scratch.release_all();
            return false;
        }
        ctx.slots[mapped] = gt;
        if (mapped != sn) ctx.slots[sn] = gt;
        if (init_grid.valid() && (rows % (init_grid.t * init_grid.h * init_grid.w)) == 0) {
            ctx.slot_grid_3d[mapped] = init_grid;
            if (mapped != sn) ctx.slot_grid_3d[sn] = init_grid;
        }
    }

    for (int oi = op_begin; oi < op_end; ++oi) {
        const auto& nd = compiled.ir.ops[static_cast<size_t>(oi)];
        ctx.op_idx = static_cast<size_t>(oi);
        dispatch_op(*impl_, nd, ctx);
        if (nd.op != OpType::CONV3D && nd.op != OpType::CONV2D && nd.op != OpType::DEPTH_TO_SPACE_3D &&
            !nd.in0.empty() && !nd.out.empty()) {
            if (auto git = ctx.slot_grid_3d.find(nd.in0); git != ctx.slot_grid_3d.end() && git->second.valid()) {
                ctx.slot_grid_3d[nd.out] = git->second;
            }
        }
    }

    std::vector<std::string> wanted;
    if (!out_slots.empty()) {
        for (const auto& [k, _] : out_slots) wanted.push_back(k);
    } else if (op_end == total_ops && !compiled.ir.output_slots.empty()) {
        wanted = compiled.ir.output_slots;
    } else if (ctx.slots.count("logits")) {
        wanted.push_back("logits");
    } else {
        wanted.push_back(compiled.ir.ops[static_cast<size_t>(op_end - 1)].out);
    }
    bool ok = true;
    for (const auto& sn : wanted) {
        auto it = ctx.slots.find(sn);
        if (it == ctx.slots.end()) continue;
        const size_t n = it->second.numel();
        auto& dst = out_slots[sn];
        dst.resize(n);
        if (n > 0 && !impl_->hal.read_buffer(it->second.buf, dst.data(), n * sizeof(float), 0)) ok = false;
    }
    impl_->scratch.release_all();
    return ok && !impl_->hal.has_error();
}

bool WgpuBackend::train_step_tokens(const CompiledIR&           compiled,
                                    const std::vector<int32_t>& tokens,
                                    const std::vector<int32_t>& targets,
                                    const TrainConfig&          train_cfg,
                                    TrainMetrics&               out_metrics,
                                    float                       max_grad_norm) {
    if (!impl_->hal.is_ready() || tokens.empty() || targets.size() != tokens.size()) return false;
    const uint32_t L = static_cast<uint32_t>(tokens.size());

    impl_->hal.clear_error();
    impl_->ensure_buf(impl_->d_tokens, L * sizeof(int32_t), "llmoo_lm_tokens");
    impl_->ensure_buf(impl_->d_labels, L * sizeof(int32_t), "llmoo_lm_targets");
    impl_->ensure_buf(impl_->d_losses, L * sizeof(float), "llmoo_lm_losses");
    impl_->ensure_buf(impl_->d_corrects, L * sizeof(uint32_t), "llmoo_lm_corrs");

    if (!impl_->hal.write_buffer(impl_->d_tokens, tokens.data(), L * sizeof(int32_t), 0)) return false;
    if (!impl_->hal.write_buffer(impl_->d_labels, targets.data(), L * sizeof(int32_t), 0)) return false;

    Impl::ExecCtx ctx;
    ctx.batch       = static_cast<int>(L);
    ctx.n_past      = 0;
    ctx.is_training = true;
    ctx.tokens_buf  = impl_->d_tokens;
    ctx.n_tokens    = static_cast<int>(L);
    ctx.compiled    = &compiled;

    std::vector<Impl::SavedOpInputs> saved(compiled.ir.ops.size());
    for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
        const auto& node = compiled.ir.ops[i];
        ctx.op_idx = i;
        if (!node.in0.empty() && ctx.slots.count(node.in0)) saved[i].in0 = ctx.slots.at(node.in0);
        if (!node.in1.empty() && ctx.slots.count(node.in1)) saved[i].in1 = ctx.slots.at(node.in1);
        if (!node.in2.empty() && ctx.slots.count(node.in2)) saved[i].in2 = ctx.slots.at(node.in2);
        dispatch_op(*impl_, node, ctx);
        if (!node.out.empty() && ctx.slots.count(node.out)) saved[i].out = ctx.slots.at(node.out);
    }

    auto lit = ctx.slots.find("logits");
    if (lit == ctx.slots.end()) {
        impl_->scratch.release_all();
        return false;
    }
    const GpuTensor& logits = lit->second;
    const uint32_t rows = static_cast<uint32_t>(logits.rows);
    const uint32_t cols = static_cast<uint32_t>(logits.cols);

    int valid_cnt = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        if (targets[r] >= 0 && static_cast<uint32_t>(targets[r]) < cols) ++valid_cnt;
    }
    const float inv_scale = (valid_cnt > 0) ? (1.0f / static_cast<float>(valid_cnt)) : 0.0f;

    GpuTensor dlogits = impl_->alloc_tensor(logits.cols, logits.rows);
    const uint32_t gx = std::min<uint32_t>(rows, 32768u);
    const uint32_t gy = div_ceil_u32(rows, gx);
    CeParams cep{rows, cols, inv_scale, -1, gx, 0u, 0u, 0u};
    impl_->hal.dispatch(impl_->pipe("cross_entropy_fwd_bwd", wgpu_shaders::kCrossEntropyFwdBwd),
                        {logits.buf, impl_->d_labels, dlogits.buf, impl_->d_losses, impl_->d_corrects},
                        &cep, sizeof(cep), gx, gy, 1u);

    if (!impl_->run_backward_and_optimize(compiled, saved, dlogits, impl_->d_tokens,
                                          static_cast<int>(L), train_cfg, max_grad_norm)) {
        impl_->scratch.release_all();
        return false;
    }

    std::vector<float>    h_losses(rows, 0.0f);
    std::vector<uint32_t> h_corrs(rows, 0u);
    const bool ok1 = impl_->hal.read_buffer(impl_->d_losses, h_losses.data(), rows * sizeof(float), 0);
    const bool ok2 = impl_->hal.read_buffer(impl_->d_corrects, h_corrs.data(), rows * sizeof(uint32_t), 0);
    impl_->scratch.release_all();
    if (!ok1 || !ok2 || impl_->hal.has_error()) return false;

    double sum_loss = 0.0;
    int    correct  = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        sum_loss += static_cast<double>(h_losses[r]);
        correct  += static_cast<int>(h_corrs[r]);
    }
    out_metrics.total    = valid_cnt;
    out_metrics.correct  = correct;
    out_metrics.loss     = (valid_cnt > 0) ? (sum_loss / static_cast<double>(valid_cnt)) : 0.0;
    out_metrics.accuracy = (valid_cnt > 0) ? (static_cast<double>(correct) / static_cast<double>(valid_cnt)) : 0.0;
    return true;
}

bool WgpuBackend::train_step_mse(const CompiledIR&         compiled,
                                 const std::vector<float>& inputs,
                                 const std::vector<float>& targets,
                                 int                       batch_size,
                                 const TrainConfig&        train_cfg,
                                 TrainMetrics&             out_metrics,
                                 float                     max_grad_norm) {
    if (!impl_->hal.is_ready() || batch_size <= 0) return false;
    const int in_dim = impl_->resolve_input_dim(compiled);
    if (in_dim <= 0) return false;

    const size_t in_bytes = static_cast<size_t>(batch_size) * static_cast<size_t>(in_dim) * sizeof(float);
    if (inputs.size() * sizeof(float) < in_bytes) return false;

    impl_->hal.clear_error();
    impl_->ensure_buf(impl_->d_inputs, in_bytes, "llmoo_mse_in");
    if (!impl_->hal.write_buffer(impl_->d_inputs, inputs.data(), in_bytes, 0)) return false;

    Impl::ExecCtx ctx;
    ctx.batch       = batch_size;
    ctx.is_training = true;
    ctx.compiled    = &compiled;
    ctx.slots["inputs"] = GpuTensor{in_dim, batch_size, impl_->d_inputs, false, 0};

    std::vector<Impl::SavedOpInputs> saved(compiled.ir.ops.size());
    for (size_t i = 0; i < compiled.ir.ops.size(); ++i) {
        const auto& node = compiled.ir.ops[i];
        ctx.op_idx = i;
        if (!node.in0.empty() && ctx.slots.count(node.in0)) saved[i].in0 = ctx.slots.at(node.in0);
        if (!node.in1.empty() && ctx.slots.count(node.in1)) saved[i].in1 = ctx.slots.at(node.in1);
        if (!node.in2.empty() && ctx.slots.count(node.in2)) saved[i].in2 = ctx.slots.at(node.in2);
        dispatch_op(*impl_, node, ctx);
        if (!node.out.empty() && ctx.slots.count(node.out)) saved[i].out = ctx.slots.at(node.out);
    }

    auto lit = ctx.slots.find("logits");
    if (lit == ctx.slots.end()) {
        impl_->scratch.release_all();
        return false;
    }
    const GpuTensor& pred = lit->second;
    const uint32_t n = static_cast<uint32_t>(pred.numel());
    if (targets.size() < n) {
        impl_->scratch.release_all();
        return false;
    }

    impl_->ensure_buf(impl_->d_targets, n * sizeof(float), "llmoo_mse_tgt");
    impl_->ensure_buf(impl_->d_losses, n * sizeof(float), "llmoo_mse_sqerr");
    if (!impl_->hal.write_buffer(impl_->d_targets, targets.data(), n * sizeof(float), 0)) {
        impl_->scratch.release_all();
        return false;
    }

    GpuTensor dpred = impl_->alloc_tensor(pred.cols, pred.rows);
    MseParams mp{n, (n > 0u) ? (1.0f / static_cast<float>(n)) : 0.0f, 0u, 0u};
    impl_->hal.dispatch(impl_->pipe("mse_loss_fwd_bwd", wgpu_shaders::kMseLossFwdBwd),
                        {pred.buf, impl_->d_targets, dpred.buf, impl_->d_losses},
                        &mp, sizeof(mp), grid_1d_256(n));

    if (!impl_->run_backward_and_optimize(compiled, saved, dpred, BufferHandle{}, 0, train_cfg, max_grad_norm)) {
        impl_->scratch.release_all();
        return false;
    }

    std::vector<float> h_sq(n, 0.0f);
    const bool ok = impl_->hal.read_buffer(impl_->d_losses, h_sq.data(), n * sizeof(float), 0);
    impl_->scratch.release_all();
    if (!ok || impl_->hal.has_error()) return false;

    double sum_sq = 0.0;
    for (float v : h_sq) sum_sq += static_cast<double>(v);
    out_metrics.total    = batch_size;
    out_metrics.correct  = 0;
    out_metrics.loss     = (n > 0u) ? (sum_sq / static_cast<double>(n)) : 0.0;
    out_metrics.accuracy = 0.0;
    return true;
}

bool WgpuBackend::export_weights_f32(std::vector<io::ExportTensorF32>& out_tensors) const {
    std::vector<std::tuple<std::string, std::vector<int64_t>, std::vector<float>>> all_w;
    if (!read_all_weights_f32(all_w)) return false;

    out_tensors.clear();
    out_tensors.reserve(all_w.size());
    for (auto& [wname, dims, vals] : all_w) {
        out_tensors.push_back(io::ExportTensorF32{
            std::move(wname),
            std::move(dims),
            std::move(vals)
        });
    }
    return true;
}

bool WgpuBackend::save_gguf(const char* gguf_path, const ModelConfig& cfg) const {
    if (!gguf_path) return false;
    std::vector<io::ExportTensorF32> tensors;
    if (!export_weights_f32(tensors)) return false;
    VocabData empty_vocab;
    std::string err;
    return io::save_model_file(gguf_path, io::ModelFileFormat::GGUF, cfg, empty_vocab, tensors, &err);
}

#ifdef LLMOO_BACKEND_WGPU
std::unique_ptr<Backend> create_backend() {
    return std::make_unique<WgpuBackend>();
}
#endif

} // namespace llmoo
