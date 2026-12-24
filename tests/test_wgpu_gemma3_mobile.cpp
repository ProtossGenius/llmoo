#include "llmoo/llmoo.hpp"
#include "../src/backend/wgpu/wgpu_backend.hpp"
#include "../src/backend/wgpu/wgpu_shaders.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x3FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            float f = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -f : f;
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

void write_u16_le(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void write_u32_le(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

// Synthetic exact-reference quantizers for Q5_0, Q5_K, Q4_1, Q5_1, Q8_0, Q4_K, Q6_K, F16

std::vector<uint8_t> make_q5_0_weights(size_t rows, size_t cols, uint32_t seed, std::vector<float>& out_ref) {
    const size_t n_blk = (rows * cols) / 32u;
    std::vector<uint8_t> raw(n_blk * 22u, 0);
    out_ref.assign(rows * cols, 0.0f);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d_dist(0.01f, 0.08f);
    for (size_t b = 0; b < n_blk; ++b) {
        uint8_t* bp = raw.data() + b * 22u;
        const uint16_t dh = f32_to_f16(d_dist(rng));
        const float d = f16_to_f32(dh);
        write_u16_le(bp, dh);
        uint32_t qh = 0u;
        uint8_t* qs = bp + 6u;
        for (size_t j = 0; j < 16u; ++j) {
            const uint32_t q0 = rng() & 31u;
            const uint32_t q1 = rng() & 31u;
            qs[j] = static_cast<uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4u));
            if (q0 & 16u) qh |= (1u << j);
            if (q1 & 16u) qh |= (1u << (j + 16u));
            out_ref[b * 32u + j]       = d * static_cast<float>(static_cast<int>(q0) - 16);
            out_ref[b * 32u + j + 16u] = d * static_cast<float>(static_cast<int>(q1) - 16);
        }
        write_u32_le(bp + 2u, qh);
    }
    return raw;
}

std::vector<uint8_t> make_q4_1_weights(size_t rows, size_t cols, uint32_t seed, std::vector<float>& out_ref) {
    const size_t n_blk = (rows * cols) / 32u;
    std::vector<uint8_t> raw(n_blk * 20u, 0);
    out_ref.assign(rows * cols, 0.0f);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d_dist(0.01f, 0.06f);
    std::uniform_real_distribution<float> m_dist(-0.4f, 0.4f);
    for (size_t b = 0; b < n_blk; ++b) {
        uint8_t* bp = raw.data() + b * 20u;
        const uint16_t dh = f32_to_f16(d_dist(rng));
        const uint16_t mh = f32_to_f16(m_dist(rng));
        const float d = f16_to_f32(dh);
        const float m = f16_to_f32(mh);
        write_u16_le(bp, dh);
        write_u16_le(bp + 2u, mh);
        uint8_t* qs = bp + 4u;
        for (size_t j = 0; j < 16u; ++j) {
            const uint32_t q0 = rng() & 15u;
            const uint32_t q1 = rng() & 15u;
            qs[j] = static_cast<uint8_t>(q0 | (q1 << 4u));
            out_ref[b * 32u + j]       = d * static_cast<float>(q0) + m;
            out_ref[b * 32u + j + 16u] = d * static_cast<float>(q1) + m;
        }
    }
    return raw;
}

std::vector<uint8_t> make_q5_1_weights(size_t rows, size_t cols, uint32_t seed, std::vector<float>& out_ref) {
    const size_t n_blk = (rows * cols) / 32u;
    std::vector<uint8_t> raw(n_blk * 24u, 0);
    out_ref.assign(rows * cols, 0.0f);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d_dist(0.01f, 0.05f);
    std::uniform_real_distribution<float> m_dist(-0.5f, 0.5f);
    for (size_t b = 0; b < n_blk; ++b) {
        uint8_t* bp = raw.data() + b * 24u;
        const uint16_t dh = f32_to_f16(d_dist(rng));
        const uint16_t mh = f32_to_f16(m_dist(rng));
        const float d = f16_to_f32(dh);
        const float m = f16_to_f32(mh);
        write_u16_le(bp, dh);
        write_u16_le(bp + 2u, mh);
        uint32_t qh = 0u;
        uint8_t* qs = bp + 8u;
        for (size_t j = 0; j < 16u; ++j) {
            const uint32_t q0 = rng() & 31u;
            const uint32_t q1 = rng() & 31u;
            qs[j] = static_cast<uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4u));
            if (q0 & 16u) qh |= (1u << j);
            if (q1 & 16u) qh |= (1u << (j + 16u));
            out_ref[b * 32u + j]       = d * static_cast<float>(q0) + m;
            out_ref[b * 32u + j + 16u] = d * static_cast<float>(q1) + m;
        }
        write_u32_le(bp + 4u, qh);
    }
    return raw;
}

std::vector<uint8_t> make_q5_k_weights(size_t rows, size_t cols, uint32_t seed, std::vector<float>& out_ref) {
    const size_t n_sb = (rows * cols) / 256u;
    std::vector<uint8_t> raw(n_sb * 176u, 0);
    out_ref.assign(rows * cols, 0.0f);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d_dist(0.0005f, 0.002f);
    auto get_sm = [](int j, const uint8_t* sc_p, uint8_t& sc, uint8_t& m) {
        if (j < 4) {
            sc = sc_p[j] & 63u;
            m  = sc_p[j + 4] & 63u;
        } else {
            sc = static_cast<uint8_t>((sc_p[j + 4] & 0xFu) | ((sc_p[j - 4] >> 6u) << 4u));
            m  = static_cast<uint8_t>((sc_p[j + 4] >> 4u) | ((sc_p[j] >> 6u) << 4u));
        }
    };
    for (size_t sb = 0; sb < n_sb; ++sb) {
        uint8_t* bp = raw.data() + sb * 176u;
        const uint16_t dh  = f32_to_f16(d_dist(rng));
        const uint16_t dmh = f32_to_f16(d_dist(rng));
        const float d    = f16_to_f32(dh);
        const float dmin = f16_to_f32(dmh);
        write_u16_le(bp, dh);
        write_u16_le(bp + 2u, dmh);
        for (int i = 0; i < 12; ++i) bp[4 + i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int i = 0; i < 32; ++i) bp[16 + i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int i = 0; i < 128; ++i) bp[48 + i] = static_cast<uint8_t>(rng() & 0xFFu);

        const uint8_t* sc_p = bp + 4u;
        const uint8_t* qh   = bp + 16u;
        const uint8_t* qs   = bp + 48u;
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            get_sm(2 * g + 0, sc_p, sc0, m0);
            get_sm(2 * g + 1, sc_p, sc1, m1);
            const float d0 = d * sc0, min0 = dmin * m0;
            const float d1 = d * sc1, min1 = dmin * m1;
            const uint8_t u1 = static_cast<uint8_t>(1u << (2 * g));
            const uint8_t u2 = static_cast<uint8_t>(1u << (2 * g + 1));
            for (int l = 0; l < 32; ++l) {
                const uint8_t q = qs[g * 32 + l];
                const uint32_t q0 = static_cast<uint32_t>(q & 0xFu) + ((qh[l] & u1) ? 16u : 0u);
                const uint32_t q1 = static_cast<uint32_t>(q >> 4u)  + ((qh[l] & u2) ? 16u : 0u);
                out_ref[sb * 256u + (2 * g + 0) * 32 + l] = d0 * static_cast<float>(q0) - min0;
                out_ref[sb * 256u + (2 * g + 1) * 32 + l] = d1 * static_cast<float>(q1) - min1;
            }
        }
    }
    return raw;
}

std::vector<uint8_t> make_q8_0_weights(size_t rows, size_t cols, uint32_t seed, std::vector<float>& out_ref) {
    const size_t n_blk = (rows * cols) / 32u;
    std::vector<uint8_t> raw(n_blk * 34u, 0);
    out_ref.assign(rows * cols, 0.0f);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d_dist(0.004f, 0.02f);
    for (size_t b = 0; b < n_blk; ++b) {
        uint8_t* bp = raw.data() + b * 34u;
        const uint16_t dh = f32_to_f16(d_dist(rng));
        const float d = f16_to_f32(dh);
        write_u16_le(bp, dh);
        for (size_t i = 0; i < 32u; ++i) {
            const int8_t q = static_cast<int8_t>((static_cast<int>(rng() % 255u)) - 127);
            bp[2u + i] = static_cast<uint8_t>(q);
            out_ref[b * 32u + i] = d * static_cast<float>(q);
        }
    }
    return raw;
}

std::vector<uint8_t> make_q4_k_weights(size_t rows, size_t cols, uint32_t seed, std::vector<float>& out_ref) {
    const size_t n_sb = (rows * cols) / 256u;
    std::vector<uint8_t> raw(n_sb * 144u, 0);
    out_ref.assign(rows * cols, 0.0f);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d_dist(0.0005f, 0.002f);
    auto get_sm = [](int j, const uint8_t* sc_p, uint8_t& sc, uint8_t& m) {
        if (j < 4) { sc = sc_p[j] & 63u; m = sc_p[j + 4] & 63u; }
        else {
            sc = static_cast<uint8_t>((sc_p[j + 4] & 0xFu) | ((sc_p[j - 4] >> 6u) << 4u));
            m  = static_cast<uint8_t>((sc_p[j + 4] >> 4u) | ((sc_p[j] >> 6u) << 4u));
        }
    };
    for (size_t sb = 0; sb < n_sb; ++sb) {
        uint8_t* bp = raw.data() + sb * 144u;
        const uint16_t dh = f32_to_f16(d_dist(rng));
        const uint16_t dmh = f32_to_f16(d_dist(rng));
        const float d = f16_to_f32(dh);
        const float dmin = f16_to_f32(dmh);
        write_u16_le(bp, dh);
        write_u16_le(bp + 2u, dmh);
        for (int i = 0; i < 12; ++i) bp[4 + i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int i = 0; i < 128; ++i) bp[16 + i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            get_sm(2 * g + 0, bp + 4, sc0, m0);
            get_sm(2 * g + 1, bp + 4, sc1, m1);
            for (int l = 0; l < 32; ++l) {
                const uint8_t q = bp[16 + g * 32 + l];
                out_ref[sb * 256u + (2 * g) * 32 + l]     = d * sc0 * (q & 0xFu) - dmin * m0;
                out_ref[sb * 256u + (2 * g + 1) * 32 + l] = d * sc1 * (q >> 4u)  - dmin * m1;
            }
        }
    }
    return raw;
}

std::vector<uint8_t> make_q6_k_weights(size_t rows, size_t cols, uint32_t seed, std::vector<float>& out_ref) {
    const size_t n_sb = (rows * cols) / 256u;
    std::vector<uint8_t> raw(n_sb * 210u, 0);
    out_ref.assign(rows * cols, 0.0f);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d_dist(0.0005f, 0.002f);
    for (size_t sb = 0; sb < n_sb; ++sb) {
        uint8_t* bp = raw.data() + sb * 210u;
        const uint16_t dh = f32_to_f16(d_dist(rng));
        const float d = f16_to_f32(dh);
        for (int i = 0; i < 128; ++i) bp[i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int i = 0; i < 64; ++i)  bp[128 + i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int i = 0; i < 16; ++i)  bp[192 + i] = static_cast<uint8_t>(static_cast<int8_t>((static_cast<int>(rng() % 15u)) - 7));
        write_u16_le(bp + 208u, dh);
        const uint8_t* ql = bp;
        const uint8_t* qh = bp + 128u;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192u);
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql_p = ql + n * 64;
            const uint8_t* qh_p = qh + n * 32;
            const int8_t*  sc_p = sc + n * 8;
            float* on = out_ref.data() + sb * 256u + n * 128u;
            for (int l = 0; l < 32; ++l) {
                const int is = l >> 4;
                const uint8_t qlo0 = ql_p[l], qlo1 = ql_p[l + 32], qhi = qh_p[l];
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
    return raw;
}

std::vector<uint8_t> make_f16_weights(size_t rows, size_t cols, uint32_t seed, std::vector<float>& out_ref) {
    const size_t n = rows * cols;
    std::vector<uint8_t> raw(n * 2u, 0);
    out_ref.assign(n, 0.0f);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (size_t i = 0; i < n; ++i) {
        const uint16_t h = f32_to_f16(dist(rng));
        write_u16_le(raw.data() + i * 2u, h);
        out_ref[i] = f16_to_f32(h);
    }
    return raw;
}

std::vector<uint8_t> make_f32_weights(size_t rows, size_t cols, uint32_t seed, std::vector<float>& out_ref) {
    const size_t n = rows * cols;
    out_ref.resize(n);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (float& v : out_ref) v = dist(rng);
    std::vector<uint8_t> raw(n * sizeof(float));
    std::memcpy(raw.data(), out_ref.data(), raw.size());
    return raw;
}

std::vector<uint8_t> make_weights_by_dtype(llmoo::DType dt, size_t rows, size_t cols,
                                           uint32_t seed, std::vector<float>& out_ref) {
    switch (dt) {
        case llmoo::DType::Q5_0: return make_q5_0_weights(rows, cols, seed, out_ref);
        case llmoo::DType::Q5_K: return make_q5_k_weights(rows, cols, seed, out_ref);
        case llmoo::DType::Q4_1: return make_q4_1_weights(rows, cols, seed, out_ref);
        case llmoo::DType::Q5_1: return make_q5_1_weights(rows, cols, seed, out_ref);
        case llmoo::DType::Q8_0: return make_q8_0_weights(rows, cols, seed, out_ref);
        case llmoo::DType::Q4_K: return make_q4_k_weights(rows, cols, seed, out_ref);
        case llmoo::DType::Q6_K: return make_q6_k_weights(rows, cols, seed, out_ref);
        case llmoo::DType::F16:  return make_f16_weights(rows, cols, seed, out_ref);
        case llmoo::DType::F32:  return make_f32_weights(rows, cols, seed, out_ref);
        default:                 return make_f32_weights(rows, cols, seed, out_ref);
    }
}

float max_rel_err(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float denom = std::max(1.0f, std::fabs(b[i]));
        mx = std::max(mx, std::fabs(a[i] - b[i]) / denom);
    }
    return mx;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

// Helper to write a minimal valid GGUF v3 file in memory
struct GgufWriter {
    std::vector<uint8_t> buf;
    void u32(uint32_t v) {
        const size_t p = buf.size();
        buf.resize(p + 4);
        std::memcpy(buf.data() + p, &v, 4);
    }
    void u64(uint64_t v) {
        const size_t p = buf.size();
        buf.resize(p + 8);
        std::memcpy(buf.data() + p, &v, 8);
    }
    void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
    void f32(float v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        u32(u);
    }
    void u8(uint8_t v) { buf.push_back(v); }
    void str(const std::string& s) {
        u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }
    void kv_str(const std::string& k, const std::string& v) { str(k); u32(8u); str(v); }
    void kv_u32(const std::string& k, uint32_t v)           { str(k); u32(4u); u32(v); }
    void kv_f32(const std::string& k, float v)              { str(k); u32(6u); f32(v); }
    void kv_bool(const std::string& k, bool v)              { str(k); u32(7u); u8(v ? 1u : 0u); }
    void kv_str_arr(const std::string& k, const std::vector<std::string>& arr) {
        str(k); u32(9u); u32(8u); u64(arr.size());
        for (const auto& s : arr) str(s);
    }
    void kv_f32_arr(const std::string& k, const std::vector<float>& arr) {
        str(k); u32(9u); u32(6u); u64(arr.size());
        for (float v : arr) f32(v);
    }
    void align32() {
        while ((buf.size() & 31u) != 0u) buf.push_back(0u);
    }
};

} // namespace

// ============================================================================
// 1. Capabilities & Mobile WGSL Driver Hardening Verification
// ============================================================================
TEST(WgpuGemma3Mobile, CapabilitiesAndShaderHardening) {
    llmoo::WgpuBackend wgpu;
    if (!wgpu.hal().is_ready()) {
        GTEST_SKIP() << "WebGPU adapter not available on this host";
    }
    const auto caps = wgpu.capabilities();
    EXPECT_TRUE(caps.has_fast_quant(llmoo::DType::Q5_0));
    EXPECT_TRUE(caps.has_fast_quant(llmoo::DType::Q5_K));
    EXPECT_TRUE(caps.has_fast_quant(llmoo::DType::Q4_1));
    EXPECT_TRUE(caps.has_fast_quant(llmoo::DType::Q5_1));

    // Verify all key shaders have zero bitcast<...i32> shifts and zero negative pow(
    const char* shaders[] = {
        llmoo::wgpu_shaders::kEmbeddingQ8_0Split,
        llmoo::wgpu_shaders::kEmbeddingQ5_0Split,
        llmoo::wgpu_shaders::kEmbeddingQ5_K,
        llmoo::wgpu_shaders::kGemvQ8_0Vec4,
        llmoo::wgpu_shaders::kGemmQ8_0Tiled32x64,
        llmoo::wgpu_shaders::kGemmQ8_0Tiled64x64,
        llmoo::wgpu_shaders::kGemvQ6_KVec4,
        llmoo::wgpu_shaders::kGemmQ6_KTiled32x64,
        llmoo::wgpu_shaders::kFusedGateUpGemvQ8_0,
        llmoo::wgpu_shaders::kFusedGateUpGemmQ8_0,
        llmoo::wgpu_shaders::kFusedGateUpGemvQ6_K,
        llmoo::wgpu_shaders::kFusedGateUpGemmQ6_K,
        llmoo::wgpu_shaders::kRope,
        llmoo::wgpu_shaders::kRope2D,
        llmoo::wgpu_shaders::kRopeRagged,
        llmoo::wgpu_shaders::kRopeCacheF32,
        llmoo::wgpu_shaders::kRopeCacheF16,
    };
    for (const char* src : shaders) {
        const std::string s(src);
        EXPECT_EQ(s.find("bitcast<i32>"), std::string::npos);
        EXPECT_EQ(s.find("bitcast<vec4<i32>>"), std::string::npos);
        EXPECT_EQ(s.find("pow("), std::string::npos);
    }
}

// ============================================================================
// 2. Native Compressed Q5_0, Q5_K, Q4_1, Q5_1 Parity vs F32 Reference
//    Covers: EMBEDDING, LINEAR (M=1, M=7 short-prefill, M=64 GEMM) + bias + residual,
//    FusedGateUpGeGLU, FusedGateUpSwiGLU, FusedQKV, and read_all_weights_f32
// ============================================================================
TEST(WgpuGemma3Mobile, QuantizedKernelsParityQ5_0_Q5_K_Q4_1_Q5_1) {
    llmoo::WgpuBackend probe;
    if (!probe.hal().is_ready()) {
        GTEST_SKIP() << "WebGPU adapter not available on this host";
    }

    const llmoo::DType dtypes[] = {
        llmoo::DType::Q5_0,
        llmoo::DType::Q5_K,
        llmoo::DType::Q4_1,
        llmoo::DType::Q5_1,
    };

    const int V  = 80;
    const int K  = 256; // divisible by 32 and 256
    const int N  = 192; // divisible by 64
    const int FF = 256;
    const int Nq = 128, Nk = 64, Nv = 64;

    for (llmoo::DType dt : dtypes) {
        SCOPED_TRACE(std::string("DType=") + llmoo::dtype_name(dt));

        std::vector<float> emb_ref, lin_ref, wg_ref, wu_ref, wq_ref, wk_ref, wv_ref;
        auto emb_raw = make_weights_by_dtype(dt, V,  K, 101u, emb_ref);
        auto lin_raw = make_weights_by_dtype(dt, N,  K, 202u, lin_ref);
        auto wg_raw  = make_weights_by_dtype(dt, FF, K, 303u, wg_ref);
        auto wu_raw  = make_weights_by_dtype(dt, FF, K, 404u, wu_ref);
        auto wq_raw  = make_weights_by_dtype(dt, Nq, K, 505u, wq_ref);
        auto wk_raw  = make_weights_by_dtype(dt, Nk, K, 606u, wk_ref);
        auto wv_raw  = make_weights_by_dtype(dt, Nv, K, 707u, wv_ref);

        std::vector<float> bias_lin, res_proj_ref, out_geglu_ref, out_qkv_ref;
        auto bias_raw     = make_f32_weights(1, N, 808u, bias_lin);
        auto bias_q_raw   = make_f32_weights(1, Nq, 809u, res_proj_ref);
        auto bias_k_raw   = make_f32_weights(1, Nk, 810u, out_geglu_ref);
        auto bias_v_raw   = make_f32_weights(1, Nv, 811u, out_qkv_ref);
        std::vector<float> bias_q = res_proj_ref;
        std::vector<float> bias_k = out_geglu_ref;
        std::vector<float> bias_v = out_qkv_ref;

        // Residual projection matrix [N, K] F32 to test FusedLinearResidual (y = linear(x) + res)
        std::vector<float> w_res_f32;
        auto w_res_raw = make_f32_weights(N, K, 909u, w_res_f32);

        // Build a graph that exercises:
        // 1) EMBEDDING (dt) -> x [M, K]
        // 2) LINEAR (dt, with bias) + RESIDUAL_ADD -> lin_res [M, N]
        // 3) FusedGateUpGeGLU (dt) -> geglu [M, FF]
        // 4) FusedGateUpSwiGLU (dt) -> swiglu [M, FF]
        // 5) FusedQKV (dt, with bias) -> q[M, Nq], k[M, Nk], v[M, Nv] -> concat [M, Nq+Nk+Nv]
        // Concatenate all outputs into `logits` so one execution checks everything at once!
        llmoo::ModelConfig cfg;
        cfg.arch = "test_quant_parity";
        cfg.set("n_embd", K);
        cfg.set("n_vocab", V);
        cfg.set("n_ctx", 128);

        llmoo::ModelIR ir;
        ir.arch_name = "test_quant_parity";
        ir.compute_schedule.enabled = true;
        ir.compute_schedule.prefill_last_token_only = false;
        {
            llmoo::OpNode n; n.op = llmoo::OpType::EMBEDDING; n.weight = "emb.weight"; n.out = "x"; n.layer_idx = 0;
            ir.ops.push_back(n);
        }
        {
            llmoo::OpNode n; n.op = llmoo::OpType::LINEAR; n.in0 = "x"; n.weight = "w_res.weight"; n.out = "res"; n.layer_idx = 1;
            ir.ops.push_back(n);
        }
        {
            llmoo::OpNode n; n.op = llmoo::OpType::LINEAR; n.in0 = "x"; n.weight = "lin.weight"; n.bias = "lin.bias"; n.out = "lin_raw"; n.layer_idx = 2;
            ir.ops.push_back(n);
        }
        {
            llmoo::OpNode n; n.op = llmoo::OpType::RESIDUAL_ADD; n.in0 = "lin_raw"; n.in1 = "res"; n.out = "lin_res"; n.layer_idx = 2;
            ir.ops.push_back(n);
        }
        // GeGLU pair (triggers FusedGateUpGeGLU!)
        {
            llmoo::OpNode n; n.op = llmoo::OpType::LINEAR; n.in0 = "x"; n.weight = "wg.weight"; n.out = "g1"; n.layer_idx = 3;
            ir.ops.push_back(n);
        }
        {
            llmoo::OpNode n; n.op = llmoo::OpType::LINEAR; n.in0 = "x"; n.weight = "wu.weight"; n.out = "u1"; n.layer_idx = 3;
            ir.ops.push_back(n);
        }
        {
            llmoo::OpNode n; n.op = llmoo::OpType::GEGLU; n.in0 = "g1"; n.in1 = "u1"; n.out = "geglu"; n.layer_idx = 3;
            ir.ops.push_back(n);
        }
        // SwiGLU pair (triggers FusedGateUpSwiGLU!)
        {
            llmoo::OpNode n; n.op = llmoo::OpType::LINEAR; n.in0 = "x"; n.weight = "wg.weight"; n.out = "g2"; n.layer_idx = 4;
            ir.ops.push_back(n);
        }
        {
            llmoo::OpNode n; n.op = llmoo::OpType::LINEAR; n.in0 = "x"; n.weight = "wu.weight"; n.out = "u2"; n.layer_idx = 4;
            ir.ops.push_back(n);
        }
        {
            llmoo::OpNode n; n.op = llmoo::OpType::SWIGLU; n.in0 = "g2"; n.in1 = "u2"; n.out = "swiglu"; n.layer_idx = 4;
            ir.ops.push_back(n);
        }
        // QKV triplet (triggers FusedQKV!)
        {
            llmoo::OpNode n; n.op = llmoo::OpType::LINEAR; n.in0 = "x"; n.weight = "wq.weight"; n.bias = "bq.bias"; n.out = "q"; n.layer_idx = 5;
            ir.ops.push_back(n);
        }
        {
            llmoo::OpNode n; n.op = llmoo::OpType::LINEAR; n.in0 = "x"; n.weight = "wk.weight"; n.bias = "bk.bias"; n.out = "k"; n.layer_idx = 5;
            ir.ops.push_back(n);
        }
        {
            llmoo::OpNode n; n.op = llmoo::OpType::LINEAR; n.in0 = "x"; n.weight = "wv.weight"; n.bias = "bv.bias"; n.out = "v"; n.layer_idx = 5;
            ir.ops.push_back(n);
        }
        // Concat everything into logits: [x | lin_res | geglu | swiglu | q | k | v]
        auto add_cat = [&](const std::string& a, const std::string& b, const std::string& o) {
            llmoo::OpNode n; n.op = llmoo::OpType::CONCAT; n.in0 = a; n.in1 = b; n.out = o;
            ir.ops.push_back(n);
        };
        add_cat("x", "lin_res", "c1");
        add_cat("c1", "geglu", "c2");
        add_cat("c2", "swiglu", "c3");
        add_cat("c3", "q", "c4");
        add_cat("c4", "k", "c5");
        add_cat("c5", "v", "logits");

        auto run_backend = [&](bool use_quant, llmoo::WgpuBackend& backend, llmoo::CompiledIR& compiled) {
            std::vector<llmoo::WgpuRawTensorDesc> descs;
            auto push = [&](const std::string& name, std::vector<int64_t> dims,
                            llmoo::DType qdt, const std::vector<uint8_t>& qraw,
                            const std::vector<float>& fref) {
                llmoo::WgpuRawTensorDesc d;
                d.name = name;
                d.dims = std::move(dims);
                if (use_quant) {
                    d.dtype  = qdt;
                    d.data   = qraw.data();
                    d.nbytes = qraw.size();
                } else {
                    d.dtype  = llmoo::DType::F32;
                    d.data   = fref.data();
                    d.nbytes = fref.size() * sizeof(float);
                }
                descs.push_back(d);
            };
            push("emb.weight",   {K, V},  dt, emb_raw, emb_ref);
            push("lin.weight",   {K, N},  dt, lin_raw, lin_ref);
            push("wg.weight",    {K, FF}, dt, wg_raw,  wg_ref);
            push("wu.weight",    {K, FF}, dt, wu_raw,  wu_ref);
            push("wq.weight",    {K, Nq}, dt, wq_raw,  wq_ref);
            push("wk.weight",    {K, Nk}, dt, wk_raw,  wk_ref);
            push("wv.weight",    {K, Nv}, dt, wv_raw,  wv_ref);
            push("w_res.weight", {K, N},  llmoo::DType::F32, w_res_raw, w_res_f32);
            push("lin.bias",     {N},     llmoo::DType::F32, bias_raw,  bias_lin);
            push("bq.bias",      {Nq},    llmoo::DType::F32, bias_q_raw, bias_q);
            push("bk.bias",      {Nk},    llmoo::DType::F32, bias_k_raw, bias_k);
            push("bv.bias",      {Nv},    llmoo::DType::F32, bias_v_raw, bias_v);

            llmoo::TensorShapeMap wshapes;
            ASSERT_TRUE(backend.load_raw_tensors(cfg, descs, wshapes));
            std::string cerr;
            ASSERT_TRUE(llmoo::compile_ir(ir, cfg, wshapes, backend.capabilities(), compiled, &cerr)) << cerr;
            ASSERT_TRUE(backend.init_caches(compiled));
        };

        llmoo::WgpuBackend q_be, ref_be;
        llmoo::CompiledIR q_comp, ref_comp;
        run_backend(true,  q_be,   q_comp);
        run_backend(false, ref_be, ref_comp);

        // Verify FusedGateUpGeGLU, FusedGateUpSwiGLU, FusedQKV, and FusedLinearResidual were actually fused!
        bool saw_geglu = false, saw_swiglu = false, saw_qkv = false, saw_linres = false;
        for (const auto& st : q_comp.exec_plan) {
            if (st.kind == llmoo::FusedStepKind::FusedGateUpGeGLU)    saw_geglu  = true;
            if (st.kind == llmoo::FusedStepKind::FusedGateUpSwiGLU)   saw_swiglu = true;
            if (st.kind == llmoo::FusedStepKind::FusedQKV)            saw_qkv    = true;
            if (st.kind == llmoo::FusedStepKind::FusedLinearResidual) saw_linres = true;
        }
        EXPECT_TRUE(saw_geglu);
        EXPECT_TRUE(saw_swiglu);
        EXPECT_TRUE(saw_qkv);
        EXPECT_TRUE(saw_linres);

        // Execute M=1 (decode GEMV), M=7 (short-prompt prefill routing), and M=64 (tiled GEMM)
        for (int M : {1, 7, 64}) {
            std::vector<int32_t> toks(static_cast<size_t>(M));
            for (int i = 0; i < M; ++i) toks[static_cast<size_t>(i)] = (i * 7 + 3) % V;

            std::vector<float> q_out, ref_out;
            ASSERT_TRUE(q_be.execute(q_comp, toks, 0, q_out));
            ASSERT_TRUE(ref_be.execute(ref_comp, toks, 0, ref_out));
            const float rel = max_rel_err(q_out, ref_out);
            EXPECT_LT(rel, 2e-3f) << "M=" << M << " dtype=" << llmoo::dtype_name(dt) << " max_rel=" << rel;
        }

        // Verify read_all_weights_f32 round-trip parity
        std::vector<std::tuple<std::string, std::vector<int64_t>, std::vector<float>>> exported;
        ASSERT_TRUE(q_be.read_all_weights_f32(exported));
        bool checked_lin = false, checked_emb = false;
        for (const auto& [name, dims, vals] : exported) {
            if (name == "lin.weight") {
                EXPECT_LT(max_abs_diff(vals, lin_ref), 1e-5f);
                checked_lin = true;
            } else if (name == "emb.weight") {
                EXPECT_LT(max_abs_diff(vals, emb_ref), 1e-5f);
                checked_emb = true;
            }
        }
        EXPECT_TRUE(checked_lin);
        EXPECT_TRUE(checked_emb);
    }
}

// ============================================================================
// 3. Forced Automatic Row-Sharding (<= 1 MiB/shard) across Q8_0, Q5_0, Q4_K, Q6_K, F16, F32
//    Covers: EMBEDDING (first/middle/last shard), LINEAR (M=1 & M=7, bias+residual),
//    execute_greedy, and read_all_weights_f32
// ============================================================================
TEST(WgpuGemma3Mobile, RowShardedWeightsParityAllDtypes) {
    llmoo::WgpuBackend probe;
    if (!probe.hal().is_ready()) {
        GTEST_SKIP() << "WebGPU adapter not available on this host";
    }

    const llmoo::DType dtypes[] = {
        llmoo::DType::Q8_0,
        llmoo::DType::Q5_0,
        llmoo::DType::Q4_K,
        llmoo::DType::Q6_K,
        llmoo::DType::F16,
        llmoo::DType::F32,
    };

    // Choose V and K so even Q4_K (0.5625 B/elem) exceeds 1 MiB -> >= 2..6 shards!
    // V = 2624 (41 * 64 -> non-power-of-two tail shard!), K = 1024 -> Q4_K size = 2624 * 4 * 144 = 1.51 MiB > 1 MiB!
    const int V = 2624;
    const int K = 1024;
    const size_t kShardLimit = 1ULL * 1024ULL * 1024ULL; // 1 MiB forced sharding

    for (llmoo::DType dt : dtypes) {
        SCOPED_TRACE(std::string("ShardedDType=") + llmoo::dtype_name(dt));

        std::vector<float> w_ref, bias_ref, res_w_ref;
        auto w_raw     = make_weights_by_dtype(dt, V, K, 1234u + static_cast<uint32_t>(dt), w_ref);
        auto bias_raw  = make_f32_weights(1, V, 2345u, bias_ref);
        auto res_w_raw = make_f32_weights(V, K, 3456u, res_w_ref);

        llmoo::ModelConfig cfg;
        cfg.arch = "test_sharded_vocab";
        cfg.set("n_embd", K);
        cfg.set("n_vocab", V);
        cfg.set("n_ctx", 32);

        // Graph: x = EMBEDDING(w) -> res = LINEAR(res_w) -> y = LINEAR(w, bias) + res -> logits
        // Tests BOTH sharded EMBEDDING and sharded LINEAR (with bias + residual) in one graph!
        llmoo::ModelIR ir;
        ir.arch_name = "test_sharded_vocab";
        ir.compute_schedule.enabled = true;
        ir.compute_schedule.prefill_last_token_only = false;
        {
            llmoo::OpNode n; n.op = llmoo::OpType::EMBEDDING; n.weight = "token_embd.weight"; n.out = "x"; n.layer_idx = 0;
            ir.ops.push_back(n);
        }
        {
            llmoo::OpNode n; n.op = llmoo::OpType::LINEAR; n.in0 = "x"; n.weight = "res_proj.weight"; n.out = "res"; n.layer_idx = 1;
            ir.ops.push_back(n);
        }
        {
            llmoo::OpNode n; n.op = llmoo::OpType::LINEAR; n.in0 = "x"; n.weight = "token_embd.weight"; n.bias = "output.bias"; n.out = "proj"; n.layer_idx = 2;
            ir.ops.push_back(n);
        }
        {
            llmoo::OpNode n; n.op = llmoo::OpType::RESIDUAL_ADD; n.in0 = "proj"; n.in1 = "res"; n.out = "logits"; n.layer_idx = 2;
            ir.ops.push_back(n);
        }

        auto init_be = [&](llmoo::WgpuBackend& be, size_t shard_bytes, llmoo::CompiledIR& comp) {
            be.set_max_weight_shard_bytes(shard_bytes);
            std::vector<llmoo::WgpuRawTensorDesc> descs = {
                {"token_embd.weight", {K, V}, dt,                w_raw.data(),     w_raw.size()},
                {"res_proj.weight",   {K, V}, llmoo::DType::F32, res_w_raw.data(), res_w_raw.size()},
                {"output.bias",       {V},    llmoo::DType::F32, bias_raw.data(),  bias_raw.size()},
            };
            llmoo::TensorShapeMap wshapes;
            ASSERT_TRUE(be.load_raw_tensors(cfg, descs, wshapes));
            std::string cerr;
            ASSERT_TRUE(llmoo::compile_ir(ir, cfg, wshapes, be.capabilities(), comp, &cerr)) << cerr;
            ASSERT_TRUE(be.init_caches(comp));
        };

        llmoo::WgpuBackend sharded_be, unsharded_be;
        llmoo::CompiledIR sharded_comp, unsharded_comp;
        init_be(sharded_be,   kShardLimit,                    sharded_comp);
        init_be(unsharded_be, 64ULL * 1024ULL * 1024ULL,      unsharded_comp);
        EXPECT_LE(sharded_be.max_weight_shard_bytes(), kShardLimit);

        // 1. M=1 across tokens in first shard (5), middle shard (1300), and last shard (2620)
        for (int32_t tok : {5, 1300, 2620}) {
            std::vector<float> sh_logits, un_logits;
            ASSERT_TRUE(sharded_be.execute(sharded_comp, {tok}, 0, sh_logits));
            ASSERT_TRUE(unsharded_be.execute(unsharded_comp, {tok}, 0, un_logits));
            EXPECT_LT(max_abs_diff(sh_logits, un_logits), 1e-3f) << "M=1 tok=" << tok;

            int32_t sh_arg = -1, un_arg = -1;
            ASSERT_TRUE(sharded_be.execute_greedy(sharded_comp, {tok}, 0, sh_arg));
            ASSERT_TRUE(unsharded_be.execute_greedy(unsharded_comp, {tok}, 0, un_arg));
            EXPECT_EQ(sh_arg, un_arg) << "execute_greedy tok=" << tok;
        }

        // 2. M=7 (exercises sharded M>1 scratch + kPasteCols + residual + short-prefill routing)
        std::vector<int32_t> prompt = {0, 63, 64, 1024, 1500, 2048, 2623};
        std::vector<float> sh_logits7, un_logits7;
        ASSERT_TRUE(sharded_be.execute(sharded_comp, prompt, 0, sh_logits7));
        ASSERT_TRUE(unsharded_be.execute(unsharded_comp, prompt, 0, un_logits7));
        EXPECT_LT(max_abs_diff(sh_logits7, un_logits7), 2e-3f) << "M=7 sharded";

        // 3. read_all_weights_f32 across all shards
        std::vector<std::tuple<std::string, std::vector<int64_t>, std::vector<float>>> exported;
        ASSERT_TRUE(sharded_be.read_all_weights_f32(exported));
        bool found_emb = false;
        for (const auto& [name, dims, vals] : exported) {
            if (name == "token_embd.weight") {
                EXPECT_LT(max_abs_diff(vals, w_ref), 1e-5f);
                found_emb = true;
            }
        }
        EXPECT_TRUE(found_emb);
    }
}

// ============================================================================
// 4. Sharded Autoregressive decode_greedy_steps_stream with Burst=3 + Mid-Burst Early Stop & KV Truncate
// ============================================================================
TEST(WgpuGemma3Mobile, ShardedDecodeGreedyStreamBurstAndTruncate) {
    llmoo::WgpuBackend probe;
    if (!probe.hal().is_ready()) {
        GTEST_SKIP() << "WebGPU adapter not available on this host";
    }

    // Tiny 1-layer causal GQA transformer with sharded Q8_0 vocab [K=256, V=5120] (>1 MiB -> sharded at 1 MiB)
    const int V = 5120;
    const int D = 256;
    const int n_head = 4, n_head_kv = 1, hd = 64;
    const int max_ctx = 64;

    std::vector<float> emb_ref, wq_ref, wk_ref, wv_ref, wo_ref;
    auto emb_raw = make_q8_0_weights(V, D, 42u, emb_ref);
    auto wq_raw  = make_q5_0_weights(n_head * hd, D, 43u, wq_ref);
    auto wk_raw  = make_q5_0_weights(n_head_kv * hd, D, 44u, wk_ref);
    auto wv_raw  = make_q5_0_weights(n_head_kv * hd, D, 45u, wv_ref);
    auto wo_raw  = make_q5_0_weights(D, n_head * hd, 46u, wo_ref);
    std::vector<float> ones_w(D, 1.0f);

    llmoo::ModelConfig cfg;
    cfg.arch = "test_mini_gemma3";
    cfg.set("n_embd", D);
    cfg.set("n_vocab", V);
    cfg.set("n_layer", 1);
    cfg.set("n_head", n_head);
    cfg.set("n_head_kv", n_head_kv);
    cfg.set("head_dim", hd);
    cfg.set("n_ctx", max_ctx);
    cfg.set("rms_eps", 1e-5f);
    cfg.set("rope_base", 10000.0f);

    llmoo::ModelIR ir;
    ir.arch_name = "test_mini_gemma3";
    ir.cached_vars.push_back({"k_cache", max_ctx, llmoo::DType::F16});
    ir.cached_vars.push_back({"v_cache", max_ctx, llmoo::DType::F16});
    { llmoo::OpNode n; n.op = llmoo::OpType::EMBEDDING; n.weight = "token_embd.weight"; n.out = "x"; ir.ops.push_back(n); }
    { llmoo::OpNode n; n.op = llmoo::OpType::RMS_NORM; n.in0 = "x"; n.weight = "norm.weight"; n.out = "xn"; ir.ops.push_back(n); }
    { llmoo::OpNode n; n.op = llmoo::OpType::LINEAR; n.in0 = "xn"; n.weight = "wq.weight"; n.out = "q0"; ir.ops.push_back(n); }
    { llmoo::OpNode n; n.op = llmoo::OpType::LINEAR; n.in0 = "xn"; n.weight = "wk.weight"; n.out = "k0"; ir.ops.push_back(n); }
    { llmoo::OpNode n; n.op = llmoo::OpType::LINEAR; n.in0 = "xn"; n.weight = "wv.weight"; n.out = "v0"; ir.ops.push_back(n); }
    { llmoo::OpNode n; n.op = llmoo::OpType::ROPE_NEOX; n.in0 = "q0"; n.out = "q"; n.attr.head_dim = hd; ir.ops.push_back(n); }
    { llmoo::OpNode n; n.op = llmoo::OpType::ROPE_NEOX; n.in0 = "k0"; n.out = "k"; n.attr.head_dim = hd; ir.ops.push_back(n); }
    { llmoo::OpNode n; n.op = llmoo::OpType::CACHE_APPEND; n.in0 = "k"; n.weight = "k_cache"; n.layer_idx = 0; n.out = "kc"; ir.ops.push_back(n); }
    { llmoo::OpNode n; n.op = llmoo::OpType::CACHE_APPEND; n.in0 = "v0"; n.weight = "v_cache"; n.layer_idx = 0; n.out = "vc"; ir.ops.push_back(n); }
    {
        llmoo::OpNode n; n.op = llmoo::OpType::GQA_ATTENTION; n.in0 = "q"; n.in1 = "kc"; n.in2 = "vc"; n.out = "ao";
        n.attr.head_dim = hd; n.attr.n_head = n_head; n.attr.n_head_kv = n_head_kv;
        ir.ops.push_back(n);
    }
    { llmoo::OpNode n; n.op = llmoo::OpType::LINEAR; n.in0 = "ao"; n.weight = "wo.weight"; n.out = "a_proj"; ir.ops.push_back(n); }
    { llmoo::OpNode n; n.op = llmoo::OpType::RESIDUAL_ADD; n.in0 = "x"; n.in1 = "a_proj"; n.out = "h"; ir.ops.push_back(n); }
    { llmoo::OpNode n; n.op = llmoo::OpType::LINEAR; n.in0 = "h"; n.weight = "output.weight"; n.out = "logits"; ir.ops.push_back(n); }

    std::vector<llmoo::WgpuRawTensorDesc> descs = {
        {"token_embd.weight", {D, V},           llmoo::DType::Q8_0, emb_raw.data(), emb_raw.size()},
        {"norm.weight",       {D},              llmoo::DType::F32,  ones_w.data(),  ones_w.size() * sizeof(float)},
        {"wq.weight",         {D, n_head * hd}, llmoo::DType::Q5_0, wq_raw.data(),  wq_raw.size()},
        {"wk.weight",         {D, n_head_kv * hd}, llmoo::DType::Q5_0, wk_raw.data(), wk_raw.size()},
        {"wv.weight",         {D, n_head_kv * hd}, llmoo::DType::Q5_0, wv_raw.data(), wv_raw.size()},
        {"wo.weight",         {n_head * hd, D}, llmoo::DType::Q5_0, wo_raw.data(),  wo_raw.size()},
    };

    llmoo::WgpuBackend be;
    be.set_max_weight_shard_bytes(1ULL * 1024ULL * 1024ULL); // forces token_embd (1.25 MiB) into 2 shards
    llmoo::TensorShapeMap wshapes;
    ASSERT_TRUE(be.load_raw_tensors(cfg, descs, wshapes));
    llmoo::CompiledIR comp;
    std::string cerr;
    ASSERT_TRUE(llmoo::compile_ir(ir, cfg, wshapes, be.capabilities(), comp, &cerr)) << cerr;
    ASSERT_TRUE(be.init_caches(comp));

    const std::vector<int32_t> prompt = {10, 2000, 5100};
    int32_t first_tok = -1;

    // 1. Baseline K=1 stream (10 steps)
    be.reset_caches();
    ASSERT_TRUE(be.execute_greedy(comp, prompt, 0, first_tok));
    be.set_stream_burst_size(1);
    std::vector<int32_t> seq_k1;
    ASSERT_TRUE(be.decode_greedy_steps_stream(comp, first_tok, static_cast<int>(prompt.size()), 10,
                                              /*eos=*/-99, /*bos=*/-98, /*stop_on_eos=*/true,
                                              [&](int32_t t) { seq_k1.push_back(t); return true; }));
    ASSERT_EQ(seq_k1.size(), 10u);

    // 2. Burst K=3 stream (full 10 steps -> must match K=1 bit-for-bit!)
    be.reset_caches();
    int32_t first_tok3 = -1;
    ASSERT_TRUE(be.execute_greedy(comp, prompt, 0, first_tok3));
    EXPECT_EQ(first_tok3, first_tok);
    be.set_stream_burst_size(3);
    std::vector<int32_t> seq_k3;
    ASSERT_TRUE(be.decode_greedy_steps_stream(comp, first_tok3, static_cast<int>(prompt.size()), 10,
                                              /*eos=*/-99, /*bos=*/-98, /*stop_on_eos=*/true,
                                              [&](int32_t t) { seq_k3.push_back(t); return true; }));
    EXPECT_EQ(seq_k3, seq_k1);

    // 3. Mid-burst early stop on step index 3 (inside burst [2, 3, 4]) via stop_on_eos=true + eos_id=seq_k1[3]
    //    Verifies truncate_caches restores KV cache to n_past + 4 so continuing yields seq_k1[4]!
    be.reset_caches();
    ASSERT_TRUE(be.execute_greedy(comp, prompt, 0, first_tok3));
    be.set_stream_burst_size(3);
    std::vector<int32_t> seq_stop;
    ASSERT_TRUE(be.decode_greedy_steps_stream(comp, first_tok3, static_cast<int>(prompt.size()), 10,
                                              /*eos=*/seq_k1[3], /*bos=*/-98, /*stop_on_eos=*/true,
                                              [&](int32_t t) { seq_stop.push_back(t); return true; }));
    ASSERT_EQ(seq_stop.size(), 3u);
    EXPECT_EQ(seq_stop[0], seq_k1[0]);
    EXPECT_EQ(seq_stop[1], seq_k1[1]);
    EXPECT_EQ(seq_stop[2], seq_k1[2]);

    // Continue from n_past + 4 feeding seq_k1[3] -> must produce seq_k1[4] (proving truncate_caches worked!)
    int32_t cont_tok = -1;
    ASSERT_TRUE(be.execute_greedy(comp, {seq_k1[3]}, static_cast<int>(prompt.size()) + 4, cont_tok));
    EXPECT_EQ(cont_tok, seq_k1[4]);
}

// ============================================================================
// 5. Gemma3 Tokenizer Flags (add_bos=true, add_space_prefix=false, <end_of_turn> eos_ids)
//    & Streaming Pread Load (LLMOO_HAS_PREAD_INIT + Model::init_from_pread)
// ============================================================================
TEST(WgpuGemma3Mobile, Gemma3TokenizerAndStreamingPreadInit) {
#ifndef LLMOO_HAS_PREAD_INIT
    FAIL() << "LLMOO_HAS_PREAD_INIT must be defined in include/llmoo/model/model.hpp";
#else
    EXPECT_EQ(LLMOO_HAS_PREAD_INIT, 1);
#endif

    // A. Direct tokenizer unit tests (Gemma3 vs legacy llama2.c default)
    {
        llmoo::VocabData v;
        v.bos_id               = 2;
        v.eos_id               = 1;
        v.add_bos              = true;
        v.has_add_bos          = true;
        v.add_space_prefix     = false;
        v.has_add_space_prefix = true;
        v.tokens = {"<pad>", "<eos>", "<bos>", "<start_of_turn>", "<end_of_turn>",
                    "\xe2\x96\x81hi", "hi", "\xe2\x96\x81", "\xe2\x96\x81h", "h", "i"};
        v.scores = {0.f, 0.f, 0.f, 0.f, 0.f, -0.5f, -0.5f, -3.f, -1.f, -4.f, -4.f};
        v.token_types = {3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1};

        llmoo::ByteBpeTokenizer tok;
        tok.init(v);
        // Should prepend bos_id=2 and NOT prepend leading ▁ (merges "h"+"i" -> token 6 = "hi", not 5 = "▁hi")
        auto ids = tok.encode(llmoo::String("hi"));
        ASSERT_EQ(ids.size(), 2u);
        EXPECT_EQ(ids[0], 2);
        EXPECT_EQ(ids[1], 6);

        // Input already starting with "<bos>" must NOT double-prepend bos_id
        auto ids2 = tok.encode(llmoo::String("<bos>hi"));
        ASSERT_EQ(ids2.size(), 2u);
        EXPECT_EQ(ids2[0], 2);
        EXPECT_EQ(ids2[1], 6);

        // Legacy llama2.c behavior: has_add_space_prefix=false, has_add_bos=false -> prepends ▁, no BOS!
        v.has_add_bos          = false;
        v.add_bos              = false;
        v.has_add_space_prefix = false;
        v.add_space_prefix     = true;
        llmoo::ByteBpeTokenizer legacy_tok;
        legacy_tok.init(v);
        auto leg_ids = legacy_tok.encode(llmoo::String("hi"));
        ASSERT_EQ(leg_ids.size(), 1u);
        EXPECT_EQ(leg_ids[0], 5); // "▁hi"
    }

    // B. Build minimal Gemma3-like GGUF v3 in memory and verify:
    //    1) load_model_pread_streaming populates add_bos=true, add_space_prefix=false, eos_ids includes <end_of_turn>
    //    2) Model::init_from_pread matches Model::init_from_memory on WGPU
    const int V = 16;
    const int D = 32;
    std::vector<float> emb_ref;
    auto emb_raw = make_q5_0_weights(V, D, 999u, emb_ref); // GGUF type 6 = Q5_0!

    std::vector<std::string> toks(V);
    std::vector<float> scores(V, -10.0f);
    for (int i = 0; i < V; ++i) toks[static_cast<size_t>(i)] = "tok" + std::to_string(i);
    toks[0] = "<pad>";
    toks[1] = "<eos>";
    toks[2] = "<bos>";
    toks[3] = "<start_of_turn>";
    toks[4] = "<end_of_turn>";
    toks[5] = "hi";
    toks[6] = "\xe2\x96\x81hi";
    toks[7] = "\xe2\x96\x81";
    toks[8] = "\xe2\x96\x81h";
    toks[9] = "h";
    toks[10] = "i";
    scores[5] = -0.5f;
    scores[6] = -0.5f;
    scores[7] = -3.0f;
    scores[8] = -1.0f;
    scores[9] = -4.0f;
    scores[10] = -4.0f;

    GgufWriter gw;
    gw.buf.insert(gw.buf.end(), {'G', 'G', 'U', 'F'});
    gw.u32(3u); // version 3
    gw.u64(1u); // tensor_count = 1
    gw.u64(11u); // kv_count = 11
    gw.kv_str("general.architecture", "llama");
    gw.kv_u32("llama.embedding_length", static_cast<uint32_t>(D));
    gw.kv_u32("llama.block_count", 1u);
    gw.kv_u32("llama.attention.head_count", 1u);
    gw.kv_u32("llama.context_length", 32u);
    gw.kv_u32("tokenizer.ggml.bos_token_id", 2u);
    gw.kv_u32("tokenizer.ggml.eos_token_id", 1u);
    gw.kv_bool("tokenizer.ggml.add_bos_token", true);
    gw.kv_bool("tokenizer.ggml.add_space_prefix", false);
    gw.kv_str_arr("tokenizer.ggml.tokens", toks);
    gw.kv_f32_arr("tokenizer.ggml.scores", scores);

    // Tensor info: token_embd.weight [D, V], ggml_type=6 (Q5_0), offset=0
    gw.str("token_embd.weight");
    gw.u32(2u);
    gw.u64(static_cast<uint64_t>(D));
    gw.u64(static_cast<uint64_t>(V));
    gw.u32(6u); // GGML_TYPE_Q5_0
    gw.u64(0u);
    gw.align32();
    gw.buf.insert(gw.buf.end(), emb_raw.begin(), emb_raw.end());

    // 1. Verify load_model_pread_streaming metadata & eos_ids
    size_t pread_calls = 0;
    llmoo::io::PreadFn pread_fn = [&](size_t offset, uint8_t* dst, size_t len) -> bool {
        ++pread_calls;
        if (offset + len > gw.buf.size()) return false;
        std::memcpy(dst, gw.buf.data() + offset, len);
        return true;
    };

    llmoo::ModelConfig mcfg;
    llmoo::VocabData mvoc;
    llmoo::TensorShapeMap mshapes;
    int streamed_tensors = 0;
    std::string err;
    ASSERT_TRUE(llmoo::io::load_model_pread_streaming(
        pread_fn, gw.buf.size(), 32, mcfg, mvoc, mshapes,
        [&](llmoo::io::RawTensorData&& t) {
            ++streamed_tensors;
            EXPECT_EQ(t.name, "token_embd.weight");
            EXPECT_EQ(t.dtype, llmoo::DType::Q5_0);
            return true;
        },
        &err));
    EXPECT_GT(pread_calls, 0u);
    EXPECT_EQ(streamed_tensors, 1);
    EXPECT_TRUE(mvoc.has_add_bos);
    EXPECT_TRUE(mvoc.add_bos);
    EXPECT_TRUE(mvoc.has_add_space_prefix);
    EXPECT_FALSE(mvoc.add_space_prefix);
    const auto eos_ids = mcfg.get_int_vec("eos_ids");
    EXPECT_NE(std::find(eos_ids.begin(), eos_ids.end(), 1), eos_ids.end()); // <eos>
    EXPECT_NE(std::find(eos_ids.begin(), eos_ids.end(), 4), eos_ids.end()); // <end_of_turn>

    // 2. Verify Model::init_from_pread matches Model::init_from_memory end-to-end on WGPU
    llmoo::WgpuBackend probe;
    if (!probe.hal().is_ready()) {
        GTEST_SKIP() << "WebGPU adapter not available on this host";
    }
    const std::string tiny_oom = R"(
@arch("tiny_pread")
fn arch(cfg: Config) -> Arch {
    let n_embd  = cfg.int("n_embd", 32);
    let n_vocab = cfg.int("n_vocab", 16);
    weight token_embd("token_embd.weight"): f32[n_embd, n_vocab];
    weight output("output.weight"): f32[n_embd, n_vocab] fallback(token_embd);
}
fn forward(a: Arch, tokens: i32[B, L]) -> f32[B, L, a.n_vocab] {
    return tokens >> embedding(a.token_embd) >> linear(a.output);
}
)";
    llmoo::Model m_pread(std::make_unique<llmoo::WgpuBackend>());
    llmoo::Model m_mem(std::make_unique<llmoo::WgpuBackend>());
    size_t pread_model_calls = 0;
    llmoo::io::PreadFn pread_fn2 = [&](size_t offset, uint8_t* dst, size_t len) -> bool {
        ++pread_model_calls;
        if (offset + len > gw.buf.size()) return false;
        std::memcpy(dst, gw.buf.data() + offset, len);
        return true;
    };
    ASSERT_TRUE(m_pread.init_from_pread(pread_fn2, gw.buf.size(), tiny_oom, 32, nullptr, 0, "tiny.gguf"));
    ASSERT_TRUE(m_mem.init_from_memory(gw.buf.data(), gw.buf.size(), tiny_oom, 32, nullptr, 0, "tiny.gguf"));
    EXPECT_GT(pread_model_calls, 0u);

    // Encode via Model::encode -> must include BOS=2 and "hi"=5 (no leading ▁)
    const auto enc = m_pread.encode(llmoo::String("hi"));
    ASSERT_EQ(enc.size(), 2u);
    EXPECT_EQ(enc[0], 2);
    EXPECT_EQ(enc[1], 5);

    std::vector<float> logits_pread, logits_mem;
    ASSERT_TRUE(m_pread.forward_tokens(enc, 0, logits_pread));
    ASSERT_TRUE(m_mem.forward_tokens(enc, 0, logits_mem));
    EXPECT_LT(max_abs_diff(logits_pread, logits_mem), 1e-6f);
}
