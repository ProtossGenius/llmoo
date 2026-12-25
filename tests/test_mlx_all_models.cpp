#include "llmoo/llmoo.hpp"
#include "llmoo/io/model_io.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

std::string asset_path(const std::string& rel) {
#ifdef LLMOO_SOURCE_DIR
    return (std::filesystem::path(LLMOO_SOURCE_DIR) / rel).string();
#else
    return rel;
#endif
}

uint16_t f32_to_fp16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x007FFFFFu;
    if (exp == 0xFFu) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    const int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = (mant | 0x00800000u) >> static_cast<uint32_t>(1 - new_exp);
        return static_cast<uint16_t>(sign | ((m + 0x00001000u) >> 13));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | ((mant + 0x00001000u) >> 13));
}

uint16_t f32_to_bf16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t lsb = (x >> 16) & 1u;
    x += 0x7FFFu + lsb;
    return static_cast<uint16_t>(x >> 16);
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

std::vector<uint8_t> encode_f32(const std::vector<float>& src) {
    std::vector<uint8_t> out(src.size() * 4);
    if (!src.empty()) std::memcpy(out.data(), src.data(), out.size());
    return out;
}

std::vector<uint8_t> encode_bf16(const std::vector<float>& src) {
    std::vector<uint8_t> out(src.size() * 2);
    for (size_t i = 0; i < src.size(); ++i) {
        write_u16_le(out.data() + i * 2, f32_to_bf16(src[i]));
    }
    return out;
}

std::vector<uint8_t> quantize_q8_0(const std::vector<float>& src) {
    const size_t n_blk = src.size() / 32;
    std::vector<uint8_t> out(n_blk * 34, 0);
    for (size_t b = 0; b < n_blk; ++b) {
        float amax = 0.0f;
        for (size_t i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[b * 32 + i]));
        const float d  = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t* bp = out.data() + b * 34;
        write_u16_le(bp, f32_to_fp16(d));
        for (size_t i = 0; i < 32; ++i) {
            int q = std::clamp(static_cast<int>(std::lround(src[b * 32 + i] * id)), -127, 127);
            bp[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
        }
    }
    return out;
}

std::vector<uint8_t> quantize_q4_0(const std::vector<float>& src) {
    const size_t n_blk = src.size() / 32;
    std::vector<uint8_t> out(n_blk * 18, 0);
    for (size_t b = 0; b < n_blk; ++b) {
        float amax = 0.0f;
        for (size_t i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[b * 32 + i]));
        const float d  = amax / 7.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t* bp = out.data() + b * 18;
        write_u16_le(bp, f32_to_fp16(d));
        for (size_t j = 0; j < 16; ++j) {
            int q0 = std::clamp(static_cast<int>(std::lround(src[b * 32 + j] * id)) + 8, 0, 15);
            int q1 = std::clamp(static_cast<int>(std::lround(src[b * 32 + j + 16] * id)) + 8, 0, 15);
            bp[2 + j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
    return out;
}

std::vector<uint8_t> quantize_q4_1(const std::vector<float>& src) {
    const size_t n_blk = src.size() / 32;
    std::vector<uint8_t> out(n_blk * 20, 0);
    for (size_t b = 0; b < n_blk; ++b) {
        float vmin = src[b * 32], vmax = src[b * 32];
        for (size_t i = 1; i < 32; ++i) {
            vmin = std::min(vmin, src[b * 32 + i]);
            vmax = std::max(vmax, src[b * 32 + i]);
        }
        const float d  = (vmax - vmin) / 15.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t* bp = out.data() + b * 20;
        write_u16_le(bp, f32_to_fp16(d));
        write_u16_le(bp + 2, f32_to_fp16(vmin));
        for (size_t j = 0; j < 16; ++j) {
            int q0 = std::clamp(static_cast<int>(std::lround((src[b * 32 + j] - vmin) * id)), 0, 15);
            int q1 = std::clamp(static_cast<int>(std::lround((src[b * 32 + j + 16] - vmin) * id)), 0, 15);
            bp[4 + j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
    return out;
}

std::vector<uint8_t> quantize_q5_0(const std::vector<float>& src) {
    const size_t n_blk = src.size() / 32;
    std::vector<uint8_t> out(n_blk * 22, 0);
    for (size_t b = 0; b < n_blk; ++b) {
        float amax = 0.0f;
        for (size_t i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[b * 32 + i]));
        const float d  = amax / 15.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t* bp = out.data() + b * 22;
        write_u16_le(bp, f32_to_fp16(d));
        uint32_t qh = 0;
        for (size_t j = 0; j < 16; ++j) {
            int q0 = std::clamp(static_cast<int>(std::lround(src[b * 32 + j] * id)) + 16, 0, 31);
            int q1 = std::clamp(static_cast<int>(std::lround(src[b * 32 + j + 16] * id)) + 16, 0, 31);
            bp[6 + j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            if (q0 & 0x10) qh |= (1u << j);
            if (q1 & 0x10) qh |= (1u << (j + 16));
        }
        write_u32_le(bp + 2, qh);
    }
    return out;
}

std::vector<uint8_t> quantize_q4_k(const std::vector<float>& src) {
    const size_t n_sb = src.size() / 256;
    std::vector<uint8_t> out(n_sb * 144, 0);
    for (size_t sb = 0; sb < n_sb; ++sb) {
        const float* base = src.data() + sb * 256;
        uint8_t* bp = out.data() + sb * 144;
        float scales[8], mins[8];
        float max_s = 0.0f, max_m = 0.0f;
        for (int g = 0; g < 8; ++g) {
            float vmin = 0.0f, vmax = base[g * 32];
            for (int l = 0; l < 32; ++l) {
                vmin = std::min(vmin, base[g * 32 + l]);
                vmax = std::max(vmax, base[g * 32 + l]);
            }
            mins[g]   = -vmin;
            scales[g] = (vmax - vmin) / 15.0f;
            max_s     = std::max(max_s, scales[g]);
            max_m     = std::max(max_m, mins[g]);
        }
        const float d    = max_s / 63.0f;
        const float dmin = max_m / 63.0f;
        write_u16_le(bp, f32_to_fp16(d));
        write_u16_le(bp + 2, f32_to_fp16(dmin));

        uint8_t qsc[8], qmn[8];
        for (int g = 0; g < 8; ++g) {
            qsc[g] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(d > 0 ? scales[g] / d : 0.0f)), 0, 63));
            qmn[g] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(dmin > 0 ? mins[g] / dmin : 0.0f)), 0, 63));
        }
        for (int j = 0; j < 4; ++j) {
            bp[4 + j]     = static_cast<uint8_t>((qsc[j] & 63u) | ((qsc[j + 4] >> 4) << 6));
            bp[4 + j + 4] = static_cast<uint8_t>((qmn[j] & 63u) | ((qmn[j + 4] >> 4) << 6));
            bp[4 + j + 8] = static_cast<uint8_t>((qsc[j + 4] & 0x0Fu) | ((qmn[j + 4] & 0x0Fu) << 4));
        }
        for (int c = 0; c < 4; ++c) {
            const float s0 = d * qsc[2 * c],     m0 = dmin * qmn[2 * c];
            const float s1 = d * qsc[2 * c + 1], m1 = dmin * qmn[2 * c + 1];
            const float is0 = (s0 > 0) ? 1.0f / s0 : 0.0f;
            const float is1 = (s1 > 0) ? 1.0f / s1 : 0.0f;
            for (int l = 0; l < 32; ++l) {
                int q0 = std::clamp(static_cast<int>(std::lround((base[(2 * c) * 32 + l] + m0) * is0)), 0, 15);
                int q1 = std::clamp(static_cast<int>(std::lround((base[(2 * c + 1) * 32 + l] + m1) * is1)), 0, 15);
                bp[16 + c * 32 + l] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    }
    return out;
}

std::vector<uint8_t> quantize_q5_k(const std::vector<float>& src) {
    // 256 elems -> 176 bytes: d(2) + dmin(2) + scales(12) + qh(32) + qs(128)
    const size_t n_sb = src.size() / 256;
    std::vector<uint8_t> out(n_sb * 176, 0);
    for (size_t sb = 0; sb < n_sb; ++sb) {
        const float* base = src.data() + sb * 256;
        uint8_t* bp = out.data() + sb * 176;
        float scales[8], mins[8];
        float max_s = 0.0f, max_m = 0.0f;
        for (int g = 0; g < 8; ++g) {
            float vmin = 0.0f, vmax = base[g * 32];
            for (int l = 0; l < 32; ++l) {
                vmin = std::min(vmin, base[g * 32 + l]);
                vmax = std::max(vmax, base[g * 32 + l]);
            }
            mins[g]   = -vmin;
            scales[g] = (vmax - vmin) / 31.0f;
            max_s     = std::max(max_s, scales[g]);
            max_m     = std::max(max_m, mins[g]);
        }
        const float d    = max_s / 63.0f;
        const float dmin = max_m / 63.0f;
        write_u16_le(bp, f32_to_fp16(d));
        write_u16_le(bp + 2, f32_to_fp16(dmin));
        uint8_t qsc[8], qmn[8];
        for (int g = 0; g < 8; ++g) {
            qsc[g] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(d > 0 ? scales[g] / d : 0.0f)), 0, 63));
            qmn[g] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(dmin > 0 ? mins[g] / dmin : 0.0f)), 0, 63));
        }
        for (int j = 0; j < 4; ++j) {
            bp[4 + j]     = static_cast<uint8_t>((qsc[j] & 63u) | ((qsc[j + 4] >> 4) << 6));
            bp[4 + j + 4] = static_cast<uint8_t>((qmn[j] & 63u) | ((qmn[j + 4] >> 4) << 6));
            bp[4 + j + 8] = static_cast<uint8_t>((qsc[j + 4] & 0x0Fu) | ((qmn[j + 4] & 0x0Fu) << 4));
        }
        uint8_t* qh = bp + 16;
        uint8_t* qs = bp + 48;
        for (int c = 0; c < 4; ++c) {
            const float s0 = d * qsc[2 * c],     m0 = dmin * qmn[2 * c];
            const float s1 = d * qsc[2 * c + 1], m1 = dmin * qmn[2 * c + 1];
            const float is0 = (s0 > 0) ? 1.0f / s0 : 0.0f;
            const float is1 = (s1 > 0) ? 1.0f / s1 : 0.0f;
            const uint8_t u1 = static_cast<uint8_t>(1u << (2 * c));
            const uint8_t u2 = static_cast<uint8_t>(1u << (2 * c + 1));
            for (int l = 0; l < 32; ++l) {
                int q0 = std::clamp(static_cast<int>(std::lround((base[(2 * c) * 32 + l] + m0) * is0)), 0, 31);
                int q1 = std::clamp(static_cast<int>(std::lround((base[(2 * c + 1) * 32 + l] + m1) * is1)), 0, 31);
                qs[c * 32 + l] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                if (q0 & 0x10) qh[l] |= u1;
                if (q1 & 0x10) qh[l] |= u2;
            }
        }
    }
    return out;
}

std::vector<uint8_t> quantize_q6_k(const std::vector<float>& src) {
    // 256 elems -> 210 bytes: ql(128) + qh(64) + scales(16) + d(2)
    const size_t n_sb = src.size() / 256;
    std::vector<uint8_t> out(n_sb * 210, 0);
    for (size_t sb = 0; sb < n_sb; ++sb) {
        const float* base = src.data() + sb * 256;
        uint8_t* bp = out.data() + sb * 210;
        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) amax = std::max(amax, std::fabs(base[i]));
        const float d = (amax > 0.0f) ? (amax / (31.0f * 16.0f)) : 0.0f;
        write_u16_le(bp + 208, f32_to_fp16(d));
        int8_t* sc = reinterpret_cast<int8_t*>(bp + 192);
        for (int blk = 0; blk < 2; ++blk) {
            uint8_t* ql_p = bp + blk * 64;
            uint8_t* qh_p = bp + 128 + blk * 32;
            int8_t*  sc_p = sc + blk * 8;
            for (int s = 0; s < 8; ++s) sc_p[s] = 16;
            const float scale = (d > 0.0f) ? (1.0f / (d * 16.0f)) : 0.0f;
            const float* in = base + blk * 128;
            for (int l = 0; l < 32; ++l) {
                int q1 = std::clamp(static_cast<int>(std::lround(in[l +  0] * scale)) + 32, 0, 63);
                int q2 = std::clamp(static_cast<int>(std::lround(in[l + 32] * scale)) + 32, 0, 63);
                int q3 = std::clamp(static_cast<int>(std::lround(in[l + 64] * scale)) + 32, 0, 63);
                int q4 = std::clamp(static_cast<int>(std::lround(in[l + 96] * scale)) + 32, 0, 63);
                ql_p[l]      = static_cast<uint8_t>((q1 & 0x0F) | ((q3 & 0x0F) << 4));
                ql_p[l + 32] = static_cast<uint8_t>((q2 & 0x0F) | ((q4 & 0x0F) << 4));
                qh_p[l]      = static_cast<uint8_t>(((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) |
                                                    (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6));
            }
        }
    }
    return out;
}

struct GgufRawTensorSpec {
    std::string          name;
    std::vector<int64_t> dims;
    uint32_t             ggml_type = 0; // 0=F32, 2=Q4_0, 3=Q4_1, 6=Q5_0, 8=Q8_0, 12=Q4_K, 13=Q5_K, 14=Q6_K
    std::vector<uint8_t> bytes;
};

bool write_custom_gguf(const std::string&                    path,
                       const llmoo::ModelConfig&             cfg,
                       const std::vector<GgufRawTensorSpec>& tensors) {
    std::vector<uint8_t> buf;
    auto push_pod = [&](const auto& v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(v));
    };
    auto push_str = [&](const std::string& s) {
        uint64_t n = s.size();
        push_pod(n);
        buf.insert(buf.end(), s.begin(), s.end());
    };
    auto align32 = [&]() {
        while ((buf.size() % 32u) != 0u) buf.push_back(0);
    };

    struct Kv {
        std::string key;
        uint32_t    type; // 4=u32, 6=f32, 8=str
        uint32_t    u32 = 0;
        float       f32 = 0.0f;
        std::string str;
    };
    std::vector<Kv> kvs;
    kvs.push_back({"general.architecture", 8, 0, 0.0f, cfg.arch});
    kvs.push_back({"llmoo.config_json", 8, 0, 0.0f, cfg.to_json()});
    const std::string pfx = cfg.arch + ".";
    if (cfg.has("n_embd"))         kvs.push_back({pfx + "embedding_length", 4, static_cast<uint32_t>(cfg.get_int("n_embd")), 0.0f, ""});
    if (cfg.has("n_ff"))           kvs.push_back({pfx + "feed_forward_length", 4, static_cast<uint32_t>(cfg.get_int("n_ff")), 0.0f, ""});
    if (cfg.has("n_layer"))        kvs.push_back({pfx + "block_count", 4, static_cast<uint32_t>(cfg.get_int("n_layer")), 0.0f, ""});
    if (cfg.has("n_head"))         kvs.push_back({pfx + "attention.head_count", 4, static_cast<uint32_t>(cfg.get_int("n_head")), 0.0f, ""});
    if (cfg.has("n_head_kv"))      kvs.push_back({pfx + "attention.head_count_kv", 4, static_cast<uint32_t>(cfg.get_int("n_head_kv")), 0.0f, ""});
    if (cfg.has("head_dim"))       kvs.push_back({pfx + "attention.key_length", 4, static_cast<uint32_t>(cfg.get_int("head_dim")), 0.0f, ""});
    if (cfg.has("n_vocab"))        kvs.push_back({pfx + "vocab_size", 4, static_cast<uint32_t>(cfg.get_int("n_vocab")), 0.0f, ""});
    if (cfg.has("rms_eps"))        kvs.push_back({pfx + "attention.layer_norm_rms_epsilon", 6, 0, cfg.get_float("rms_eps"), ""});
    if (cfg.has("rope_base"))      kvs.push_back({pfx + "rope.freq_base", 6, 0, cfg.get_float("rope_base"), ""});
    if (cfg.has("sliding_window")) kvs.push_back({pfx + "attention.sliding_window", 4, static_cast<uint32_t>(cfg.get_int("sliding_window")), 0.0f, ""});

    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    push_pod(uint32_t{3});
    push_pod(static_cast<uint64_t>(tensors.size()));
    push_pod(static_cast<uint64_t>(kvs.size()));

    for (const auto& kv : kvs) {
        push_str(kv.key);
        push_pod(kv.type);
        if (kv.type == 8) push_str(kv.str);
        else if (kv.type == 6) push_pod(kv.f32);
        else push_pod(kv.u32);
    }

    uint64_t off = 0;
    for (const auto& t : tensors) {
        push_str(t.name);
        push_pod(static_cast<uint32_t>(t.dims.size()));
        for (int64_t d : t.dims) push_pod(static_cast<uint64_t>(d));
        push_pod(t.ggml_type);
        push_pod(off);
        off = ((off + t.bytes.size() + 31ULL) / 32ULL) * 32ULL;
    }

    align32();
    for (const auto& t : tensors) {
        buf.insert(buf.end(), t.bytes.begin(), t.bytes.end());
        const size_t pad = (((t.bytes.size() + 31u) / 32u) * 32u) - t.bytes.size();
        buf.insert(buf.end(), pad, 0);
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return ofs.good();
}

std::vector<float> make_random_vec(size_t n, std::mt19937& rng, float scale = 0.08f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

int argmax_vec(const std::vector<float>& v) {
    int best = 0;
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[static_cast<size_t>(best)]) best = static_cast<int>(i);
    }
    return best;
}

// Helper to pack a BF16 MLX-affine 8-bit quantized RawTensorData (gs=64) for synthetic qwen4 / affine tests
llmoo::io::RawTensorData make_mlx_affine_q8(const std::string&          name,
                                            const std::vector<int64_t>& dims,
                                            std::mt19937&               rng,
                                            float                       scale = 0.06f) {
    llmoo::io::RawTensorData td;
    td.name  = name;
    td.dims  = dims;
    td.dtype = llmoo::DType::Q8_0;
    const int64_t in_f = dims[0];
    int64_t total_rows = 1;
    for (size_t d = 1; d < dims.size(); ++d) total_rows *= dims[d];
    const int gs = 64;
    const int64_t n_groups = in_f / gs;

    std::vector<float> src = make_random_vec(static_cast<size_t>(total_rows * in_f), rng, scale);
    std::vector<uint8_t> w_bytes(static_cast<size_t>(total_rows * in_f));
    std::vector<uint8_t> s_bytes(static_cast<size_t>(total_rows * n_groups) * 2);
    std::vector<uint8_t> b_bytes(static_cast<size_t>(total_rows * n_groups) * 2);

    for (int64_t r = 0; r < total_rows; ++r) {
        for (int64_t g = 0; g < n_groups; ++g) {
            const float* grp = src.data() + r * in_f + g * gs;
            float vmin = grp[0], vmax = grp[0];
            for (int j = 1; j < gs; ++j) {
                vmin = std::min(vmin, grp[j]);
                vmax = std::max(vmax, grp[j]);
            }
            const float sc = (vmax - vmin) / 255.0f;
            const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            const size_t sb_idx = static_cast<size_t>(r * n_groups + g);
            write_u16_le(s_bytes.data() + sb_idx * 2, f32_to_bf16(sc));
            write_u16_le(b_bytes.data() + sb_idx * 2, f32_to_bf16(vmin));
            for (int j = 0; j < gs; ++j) {
                int q = std::clamp(static_cast<int>(std::lround((grp[j] - vmin) * isc)), 0, 255);
                w_bytes[static_cast<size_t>(r * in_f + g * gs + j)] = static_cast<uint8_t>(q);
            }
        }
    }
    td.bytes                  = std::move(w_bytes);
    td.mlx_affine.enabled     = true;
    td.mlx_affine.bits        = 8;
    td.mlx_affine.group_size  = gs;
    td.mlx_affine.scale_dtype = llmoo::DType::BF16;
    td.mlx_affine.scales      = std::move(s_bytes);
    td.mlx_affine.biases      = std::move(b_bytes);
    return td;
}

llmoo::io::RawTensorData make_dense_bf16_tensor(const std::string&          name,
                                                const std::vector<int64_t>& dims,
                                                std::mt19937&               rng,
                                                float                       scale = 0.06f,
                                                bool                        ones  = false) {
    llmoo::io::RawTensorData td;
    td.name  = name;
    td.dims  = dims;
    td.dtype = llmoo::DType::BF16;
    size_t n = 1;
    for (int64_t d : dims) n *= static_cast<size_t>(d);
    std::vector<float> vals = ones ? std::vector<float>(n, 1.0f) : make_random_vec(n, rng, scale);
    td.bytes = encode_bf16(vals);
    return td;
}

llmoo::io::RawTensorData make_dense_f32_tensor(const std::string&          name,
                                               const std::vector<int64_t>& dims,
                                               std::mt19937&               rng,
                                               float                       scale = 0.06f,
                                               bool                        ones  = false) {
    llmoo::io::RawTensorData td;
    td.name  = name;
    td.dims  = dims;
    td.dtype = llmoo::DType::F32;
    size_t n = 1;
    for (int64_t d : dims) n *= static_cast<size_t>(d);
    std::vector<float> vals = ones ? std::vector<float>(n, 1.0f) : make_random_vec(n, rng, scale);
    td.bytes = encode_f32(vals);
    return td;
}

} // namespace

// ============================================================================
// Test 1: Lossless GGUF Quantized Formats (Q8_0, Q4_0, Q4_1, Q5_0, Q4_K,
//         Mixed Q4_K+Q6_K+Q5_K Gemma3) — MLX vs CPU Parity & Compressed Roofline
// ============================================================================
TEST(MlxAllModelsTest, QuantizedGgufLosslessParityAndRooflineBytes) {
#ifndef LLMOO_BACKEND_MLX
    GTEST_SKIP() << "Requires LLMOO_BACKEND_MLX";
#else
    struct QuantCase {
        const char* name;
        uint32_t    ggml_type;
        std::vector<uint8_t> (*quant_fn)(const std::vector<float>&);
        float       max_tol;
    };
    const QuantCase cases[] = {
        {"Q8_0", 8,  quantize_q8_0, 0.08f},
        {"Q4_0", 2,  quantize_q4_0, 0.08f},
        {"Q4_1", 3,  quantize_q4_1, 0.08f},
        {"Q5_0", 6,  quantize_q5_0, 0.08f},
        {"Q4_K", 12, quantize_q4_k, 0.08f},
    };

    const int D = 256, FF = 256, NL = 2, NH = 4, NKV = 2, HD = 64, V = 64;
    const int QDIM = NH * HD, KVDIM = NKV * HD;
    const std::vector<int32_t> prompt = {1, 7, 15, 23};

    for (const auto& tc : cases) {
        std::mt19937 rng(100 + tc.ggml_type);
        llmoo::ModelConfig cfg;
        cfg.arch = "qwen2";
        cfg.set("n_embd", D);
        cfg.set("n_ff", FF);
        cfg.set("n_layer", NL);
        cfg.set("n_head", NH);
        cfg.set("n_head_kv", NKV);
        cfg.set("head_dim", HD);
        cfg.set("n_vocab", V);
        cfg.set("rms_eps", 1e-6f);
        cfg.set("rope_base", 1000000.0f);

        std::vector<GgufRawTensorSpec> tensors;
        auto add_q2d = [&](const std::string& nm, int64_t in_f, int64_t out_f) {
            auto f = make_random_vec(static_cast<size_t>(in_f * out_f), rng, 0.07f);
            tensors.push_back({nm, {in_f, out_f}, tc.ggml_type, tc.quant_fn(f)});
        };
        auto add_f1d = [&](const std::string& nm, int64_t len, bool ones) {
            std::vector<float> f = ones ? std::vector<float>(static_cast<size_t>(len), 1.0f)
                                        : make_random_vec(static_cast<size_t>(len), rng, 0.05f);
            tensors.push_back({nm, {len}, 0, encode_f32(f)});
        };

        add_q2d("token_embd.weight", D, V);
        add_f1d("output_norm.weight", D, true);
        add_q2d("output.weight", D, V);
        for (int l = 0; l < NL; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_f1d(p + "attn_norm.weight", D, true);
            add_q2d(p + "attn_q.weight", D, QDIM);
            add_f1d(p + "attn_q.bias", QDIM, false);
            add_q2d(p + "attn_k.weight", D, KVDIM);
            add_f1d(p + "attn_k.bias", KVDIM, false);
            add_q2d(p + "attn_v.weight", D, KVDIM);
            add_f1d(p + "attn_v.bias", KVDIM, false);
            add_q2d(p + "attn_output.weight", QDIM, D);
            add_f1d(p + "ffn_norm.weight", D, true);
            add_q2d(p + "ffn_gate.weight", D, FF);
            add_q2d(p + "ffn_up.weight", D, FF);
            add_q2d(p + "ffn_down.weight", FF, D);
        }

        const std::string path = std::string("/tmp/llmoo_mlx_test_") + tc.name + ".gguf";
        ASSERT_TRUE(write_custom_gguf(path, cfg, tensors)) << tc.name;

        llmoo::Model mlx_m;
        llmoo::Model cpu_m(llmoo::create_cpu_backend());
        ASSERT_TRUE(mlx_m.init(path.c_str(), 128)) << tc.name << ": " << mlx_m.last_error();
        ASSERT_TRUE(cpu_m.init(path.c_str(), 128)) << tc.name << ": " << cpu_m.last_error();

        // Check Roofline ACTIVE_BYTES_PER_TOK reflects exact compressed quantized bytes (not inflated F16 or CPU F32)
        const auto rf_mlx = mlx_m.compute_roofline(16, 16);
        const auto rf_cpu = cpu_m.compute_roofline(16, 16);
        const size_t total_2d_elems =
            static_cast<size_t>(D * V) +
            static_cast<size_t>(NL) * static_cast<size_t>(D * QDIM + 2 * D * KVDIM + QDIM * D + 3 * D * FF);
        const size_t f16_bytes = total_2d_elems * 2u;
        const llmoo::DType qdt = (tc.ggml_type == 8) ? llmoo::DType::Q8_0
                               : (tc.ggml_type == 2) ? llmoo::DType::Q4_0
                               : (tc.ggml_type == 3) ? llmoo::DType::Q4_1
                               : (tc.ggml_type == 6) ? llmoo::DType::Q5_0
                                                     : llmoo::DType::Q4_K;
        const size_t expected_quant_bytes =
            llmoo::dtype_nbytes(qdt, static_cast<size_t>(D)) + // 1 embedding row
            llmoo::dtype_nbytes(qdt, total_2d_elems) +
            static_cast<size_t>(D + NL * (2 * D + QDIM + 2 * KVDIM)) * 4u; // 1D F32 norms + biases
        EXPECT_LT(rf_mlx.active_weight_bytes_per_tok, f16_bytes)
            << tc.name << " active_bytes=" << rf_mlx.active_weight_bytes_per_tok << " vs f16=" << f16_bytes;
        EXPECT_LE(rf_mlx.active_weight_bytes_per_tok, rf_cpu.active_weight_bytes_per_tok);
        EXPECT_EQ(rf_cpu.active_weight_bytes_per_tok, expected_quant_bytes)
            << tc.name << " CPU direct quantized GEMV expected exact compressed bytes";
        EXPECT_EQ(rf_mlx.active_weight_bytes_per_tok, expected_quant_bytes)
            << tc.name << " expected exact compressed bytes";

        // Prefill parity
        std::vector<float> mlx_logits, cpu_logits;
        mlx_m.reset_caches();
        cpu_m.reset_caches();
        ASSERT_TRUE(mlx_m.forward_tokens(prompt, 0, mlx_logits));
        ASSERT_TRUE(cpu_m.forward_tokens(prompt, 0, cpu_logits));
        ASSERT_EQ(mlx_logits.size(), cpu_logits.size());

        float max_diff = 0.0f;
        for (size_t i = 0; i < mlx_logits.size(); ++i) {
            ASSERT_TRUE(std::isfinite(mlx_logits[i]));
            max_diff = std::max(max_diff, std::fabs(mlx_logits[i] - cpu_logits[i]));
        }
        int mlx_top1 = argmax_vec(mlx_logits);
        int cpu_top1 = argmax_vec(cpu_logits);
        EXPECT_LE(max_diff, tc.max_tol) << tc.name << " prefill max_diff=" << max_diff;
        EXPECT_EQ(mlx_top1, cpu_top1) << tc.name << " prefill top-1 mismatch";

        // 3-step decode parity
        int32_t cur_tok = static_cast<int32_t>(cpu_top1);
        float max_dec_diff = 0.0f;
        for (int step = 0; step < 3; ++step) {
            const int n_past = static_cast<int>(prompt.size()) + step;
            ASSERT_TRUE(mlx_m.forward_tokens({cur_tok}, n_past, mlx_logits));
            ASSERT_TRUE(cpu_m.forward_tokens({cur_tok}, n_past, cpu_logits));
            for (size_t i = 0; i < mlx_logits.size(); ++i) {
                ASSERT_TRUE(std::isfinite(mlx_logits[i]));
                max_dec_diff = std::max(max_dec_diff, std::fabs(mlx_logits[i] - cpu_logits[i]));
            }
            EXPECT_EQ(argmax_vec(mlx_logits), argmax_vec(cpu_logits))
                << tc.name << " decode step=" << step << " top-1 mismatch";
            cur_tok = static_cast<int32_t>(argmax_vec(cpu_logits));
        }
        EXPECT_LE(max_dec_diff, tc.max_tol) << tc.name << " decode max_diff=" << max_dec_diff;

        std::printf("[QuantParity] %-12s active_bytes=%zu (vs f16=%zu) prefill_diff=%.5f decode_diff=%.5f top1=MATCH\n",
                    tc.name, rf_mlx.active_weight_bytes_per_tok, f16_bytes, max_diff, max_dec_diff);
        std::filesystem::remove(path);
    }

    // Mixed Q4_K + Q6_K + Q5_K (Gemma3-style with SWA Ring + Global Append + GEGLU)
    {
        std::mt19937 rng(777);
        llmoo::ModelConfig cfg;
        cfg.arch = "gemma3";
        cfg.set("n_embd", D);
        cfg.set("n_ff", FF);
        cfg.set("n_layer", 2);
        cfg.set("n_head", NH);
        cfg.set("n_head_kv", NKV);
        cfg.set("head_dim", HD);
        cfg.set("n_vocab", V);
        cfg.set("sliding_window", 4);
        cfg.set("rms_eps", 1e-6f);
        cfg.set("swa_rope_base", 10000.0f);
        cfg.set("global_rope_base", 1000000.0f);

        std::vector<GgufRawTensorSpec> tensors;
        auto add_q4k = [&](const std::string& nm, int64_t in_f, int64_t out_f) {
            tensors.push_back({nm, {in_f, out_f}, 12, quantize_q4_k(make_random_vec(static_cast<size_t>(in_f * out_f), rng, 0.05f))});
        };
        auto add_q5k = [&](const std::string& nm, int64_t in_f, int64_t out_f) {
            tensors.push_back({nm, {in_f, out_f}, 13, quantize_q5_k(make_random_vec(static_cast<size_t>(in_f * out_f), rng, 0.05f))});
        };
        auto add_q6k = [&](const std::string& nm, int64_t in_f, int64_t out_f) {
            tensors.push_back({nm, {in_f, out_f}, 14, quantize_q6_k(make_random_vec(static_cast<size_t>(in_f * out_f), rng, 0.05f))});
        };
        auto add_norm = [&](const std::string& nm, int64_t len) {
            tensors.push_back({nm, {len}, 0, encode_f32(std::vector<float>(static_cast<size_t>(len), 1.0f))});
        };

        add_q6k("token_embd.weight", D, V);
        add_norm("output_norm.weight", D);
        for (int l = 0; l < 2; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_norm(p + "attn_norm.weight", D);
            add_q4k(p + "attn_q.weight", D, QDIM);
            add_q4k(p + "attn_k.weight", D, KVDIM);
            add_q4k(p + "attn_v.weight", D, KVDIM);
            add_norm(p + "attn_q_norm.weight", HD);
            add_norm(p + "attn_k_norm.weight", HD);
            add_q5k(p + "attn_output.weight", QDIM, D);
            add_norm(p + "post_attention_norm.weight", D);
            add_norm(p + "ffn_norm.weight", D);
            add_q4k(p + "ffn_gate.weight", D, FF);
            add_q4k(p + "ffn_up.weight", D, FF);
            add_q6k(p + "ffn_down.weight", FF, D);
            add_norm(p + "post_ffw_norm.weight", D);
        }

        const std::string path = "/tmp/llmoo_mlx_test_gemma3_mixed.gguf";
        ASSERT_TRUE(write_custom_gguf(path, cfg, tensors));

        llmoo::Model mlx_m;
        llmoo::Model cpu_m(llmoo::create_cpu_backend());
        ASSERT_TRUE(mlx_m.init(path.c_str(), 128)) << mlx_m.last_error();
        ASSERT_TRUE(cpu_m.init(path.c_str(), 128)) << cpu_m.last_error();

        const auto rf_mlx = mlx_m.compute_roofline(16, 16);
        const size_t total_2d_elems =
            static_cast<size_t>(D * V) +
            2u * static_cast<size_t>(D * QDIM + 2 * D * KVDIM + QDIM * D + 3 * D * FF);
        const size_t f16_bytes = total_2d_elems * 2u;
        EXPECT_LT(rf_mlx.active_weight_bytes_per_tok, f16_bytes);

        std::vector<float> mlx_logits, cpu_logits;
        mlx_m.reset_caches();
        cpu_m.reset_caches();
        ASSERT_TRUE(mlx_m.forward_tokens(prompt, 0, mlx_logits));
        ASSERT_TRUE(cpu_m.forward_tokens(prompt, 0, cpu_logits));

        float max_diff = 0.0f;
        for (size_t i = 0; i < mlx_logits.size(); ++i) {
            ASSERT_TRUE(std::isfinite(mlx_logits[i]));
            max_diff = std::max(max_diff, std::fabs(mlx_logits[i] - cpu_logits[i]));
        }
        EXPECT_LE(max_diff, 0.15f) << "Gemma3 mixed prefill max_diff=" << max_diff;
        EXPECT_EQ(argmax_vec(mlx_logits), argmax_vec(cpu_logits)) << "Gemma3 mixed prefill top-1 mismatch";

        // Decode past sliding_window=4 to exercise Ring wrap-around fast SDPA!
        int32_t cur_tok = static_cast<int32_t>(argmax_vec(cpu_logits));
        float max_dec_diff = 0.0f;
        for (int step = 0; step < 5; ++step) {
            const int n_past = static_cast<int>(prompt.size()) + step;
            ASSERT_TRUE(mlx_m.forward_tokens({cur_tok}, n_past, mlx_logits));
            ASSERT_TRUE(cpu_m.forward_tokens({cur_tok}, n_past, cpu_logits));
            for (size_t i = 0; i < mlx_logits.size(); ++i) {
                ASSERT_TRUE(std::isfinite(mlx_logits[i]));
                max_dec_diff = std::max(max_dec_diff, std::fabs(mlx_logits[i] - cpu_logits[i]));
            }
            EXPECT_EQ(argmax_vec(mlx_logits), argmax_vec(cpu_logits)) << "Gemma3 mixed decode step=" << step;
            cur_tok = static_cast<int32_t>(argmax_vec(cpu_logits));
        }
        EXPECT_LE(max_dec_diff, 0.15f) << "Gemma3 mixed decode max_diff=" << max_dec_diff;
        std::printf("[QuantParity] %-12s active_bytes=%zu (vs f16=%zu) prefill_diff=%.5f decode_diff=%.5f top1=MATCH\n",
                    "Gemma3_Mixed", rf_mlx.active_weight_bytes_per_tok, f16_bytes, max_diff, max_dec_diff);
        std::filesystem::remove(path);
    }
#endif
}

// ============================================================================
// Test 2: All 19/19 arch/*.oom Models Compile & Execute Cleanly on MlxBackend
// ============================================================================
TEST(MlxAllModelsTest, All19BuiltinOomModelsCompileAndExecute) {
#ifndef LLMOO_BACKEND_MLX
    GTEST_SKIP() << "Requires LLMOO_BACKEND_MLX";
#else
    struct BenchRow {
        std::string arch;
        std::string mode;
        double      compile_ms = 0.0;
        double      prefill_ms = 0.0;
        double      decode_ms  = 0.0;
        size_t      out_elems  = 0;
        bool        ok         = false;
    };
    std::vector<BenchRow> rows;

    auto verify_finite = [](const std::vector<float>& v, const std::string& tag) {
        ASSERT_FALSE(v.empty()) << tag << " produced empty output";
        for (size_t i = 0; i < v.size(); ++i) {
            ASSERT_TRUE(std::isfinite(v[i])) << tag << " non-finite output at " << i;
        }
    };

    auto run_token_llm = [&](const std::string& arch_name, llmoo::ModelConfig cfg, uint64_t seed) {
        BenchRow row;
        row.arch = arch_name;
        row.mode = "prefill+decode";
        auto t0 = std::chrono::steady_clock::now();
        llmoo::Model m;
        ASSERT_TRUE(m.init_empty(cfg, seed)) << arch_name << ": " << m.last_error();
        auto t1 = std::chrono::steady_clock::now();
        row.compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8};
        std::vector<float> logits;
        m.reset_caches();
        auto tp0 = std::chrono::steady_clock::now();
        ASSERT_TRUE(m.forward_tokens(prompt, 0, logits)) << arch_name;
        auto tp1 = std::chrono::steady_clock::now();
        row.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        verify_finite(logits, arch_name + " prefill");

        std::vector<int32_t> gen;
        int32_t next_tok = static_cast<int32_t>(argmax_vec(logits));
        auto td0 = std::chrono::steady_clock::now();
        ASSERT_TRUE(m.decode_greedy_steps(next_tok, static_cast<int>(prompt.size()), 4, false, gen)) << arch_name;
        auto td1 = std::chrono::steady_clock::now();
        row.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        ASSERT_EQ(gen.size(), 4u) << arch_name;
        row.out_elems = logits.size();
        row.ok        = true;
        rows.push_back(row);
    };

    auto run_parsed_llm = [&](const std::string& arch_name, const llmoo::io::ParsedModel& parsed) {
        BenchRow row;
        row.arch = arch_name;
        row.mode = "prefill+decode";
        auto t0 = std::chrono::steady_clock::now();
        auto backend = llmoo::create_backend();
        llmoo::ModelConfig cfg;
        llmoo::VocabData vocab;
        llmoo::TensorShapeMap shapes;
        ASSERT_TRUE(backend->load_parsed_model(parsed, cfg, vocab, shapes)) << arch_name;
        llmoo::ModelIR ir;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().build(cfg.arch, cfg, shapes, ir)) << arch_name;
        llmoo::CompiledIR comp;
        std::string err;
        ASSERT_TRUE(llmoo::compile_ir(ir, cfg, shapes, backend->capabilities(), comp, &err))
            << arch_name << ": " << err;
        ASSERT_TRUE(backend->init_caches(comp)) << arch_name;
        auto t1 = std::chrono::steady_clock::now();
        row.compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6};
        std::vector<float> logits;
        backend->reset_caches();
        auto tp0 = std::chrono::steady_clock::now();
        ASSERT_TRUE(backend->execute(comp, prompt, 0, logits)) << arch_name;
        auto tp1 = std::chrono::steady_clock::now();
        row.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        verify_finite(logits, arch_name + " prefill");

        std::vector<int32_t> gen;
        int32_t next_tok = static_cast<int32_t>(argmax_vec(logits));
        auto td0 = std::chrono::steady_clock::now();
        ASSERT_TRUE(backend->decode_greedy_steps(comp, next_tok, static_cast<int>(prompt.size()), 4, -1, -1, false, gen))
            << arch_name;
        auto td1 = std::chrono::steady_clock::now();
        row.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        ASSERT_EQ(gen.size(), 4u) << arch_name;
        row.out_elems = logits.size();
        row.ok        = true;
        rows.push_back(row);
    };

    // 1. qwen2
    {
        llmoo::ModelConfig cfg;
        cfg.arch = "qwen2";
        cfg.set("n_embd", 64); cfg.set("n_ff", 128); cfg.set("n_layer", 2);
        cfg.set("n_head", 4); cfg.set("n_head_kv", 2); cfg.set("head_dim", 16);
        cfg.set("n_vocab", 64); cfg.set("n_ctx", 64);
        run_token_llm("qwen2", cfg, 1);
    }

    // 2. qwen3
    {
        llmoo::ModelConfig cfg;
        cfg.arch = "qwen3";
        cfg.set("n_embd", 64); cfg.set("n_ff", 128); cfg.set("n_layer", 2);
        cfg.set("n_head", 4); cfg.set("n_head_kv", 2); cfg.set("head_dim", 16);
        cfg.set("n_vocab", 64); cfg.set("n_ctx", 64);
        run_token_llm("qwen3", cfg, 2);
    }

    // 3. qwen3_moe
    {
        llmoo::ModelConfig cfg;
        cfg.arch = "qwen3_moe";
        cfg.set("n_embd", 64); cfg.set("n_ff", 96); cfg.set("n_layer", 2);
        cfg.set("n_head", 4); cfg.set("n_head_kv", 2); cfg.set("head_dim", 16);
        cfg.set("n_experts", 4); cfg.set("n_experts_used", 2);
        cfg.set("n_vocab", 64); cfg.set("n_ctx", 64);
        run_token_llm("qwen3_moe", cfg, 3);
    }

    // 4. qwen3_5 (hybrid GatedDeltaNet + GQA w/ attn_output_gate + add_one RMSNorm)
    {
        std::mt19937 rng(4);
        llmoo::io::ParsedModel pm;
        const int D = 128, FF = 128, NH = 2, NKV = 2, HD = 64, V = 64;
        const int HK = 2, DK = 64, HV = 4, DV = 64;
        const int CONV_DIM = HK * DK * 2 + HV * DV;
        pm.cfg.arch = "qwen3_5";
        pm.cfg.set("n_embd", D); pm.cfg.set("n_ff", FF); pm.cfg.set("n_layer", 2);
        pm.cfg.set("n_head", NH); pm.cfg.set("n_head_kv", NKV); pm.cfg.set("head_dim", HD);
        pm.cfg.set("n_vocab", V); pm.cfg.set("n_ctx", 64);
        pm.cfg.set("rms_eps", 1e-6f); pm.cfg.set("rope_base", 10000000.0f);
        pm.cfg.set("partial_rotary_factor", 0.25f);
        pm.cfg.set("attn_output_gate", true);
        pm.cfg.set("rms_norm_add_one", true);
        pm.cfg.set("linear_conv_kernel_dim", 4);
        pm.cfg.set("linear_num_key_heads", HK); pm.cfg.set("linear_key_head_dim", DK);
        pm.cfg.set("linear_num_value_heads", HV); pm.cfg.set("linear_value_head_dim", DV);
        pm.cfg.set("layer_types", std::vector<std::string>{"linear_attention", "full_attention"});

        pm.tensors.push_back(make_dense_bf16_tensor("language_model.model.embed_tokens.weight", {D, V}, rng));
        pm.tensors.push_back(make_dense_bf16_tensor("language_model.model.norm.weight", {D}, rng, 0.02f));
        pm.tensors.push_back(make_dense_bf16_tensor("language_model.lm_head.weight", {D, V}, rng));
        for (int l = 0; l < 2; ++l) {
            const std::string p = "language_model.model.layers." + std::to_string(l) + ".";
            pm.tensors.push_back(make_dense_bf16_tensor(p + "input_layernorm.weight", {D}, rng, 0.02f));
            pm.tensors.push_back(make_dense_bf16_tensor(p + "post_attention_layernorm.weight", {D}, rng, 0.02f));
            pm.tensors.push_back(make_dense_bf16_tensor(p + "mlp.gate_proj.weight", {D, FF}, rng));
            pm.tensors.push_back(make_dense_bf16_tensor(p + "mlp.up_proj.weight", {D, FF}, rng));
            pm.tensors.push_back(make_dense_bf16_tensor(p + "mlp.down_proj.weight", {FF, D}, rng));
            if (l == 0) {
                const std::string g = p + "linear_attn.";
                pm.tensors.push_back(make_dense_bf16_tensor(g + "in_proj_qkv.weight", {D, CONV_DIM}, rng));
                pm.tensors.push_back(make_dense_bf16_tensor(g + "in_proj_z.weight", {D, HV * DV}, rng));
                pm.tensors.push_back(make_dense_bf16_tensor(g + "in_proj_b.weight", {D, HV}, rng));
                pm.tensors.push_back(make_dense_bf16_tensor(g + "in_proj_a.weight", {D, HV}, rng));
                pm.tensors.push_back(make_dense_bf16_tensor(g + "conv1d.weight", {1, 4, CONV_DIM}, rng));
                pm.tensors.push_back(make_dense_f32_tensor(g + "A_log", {HV}, rng, 0.1f));
                pm.tensors.push_back(make_dense_f32_tensor(g + "dt_bias", {HV}, rng, 0.1f));
                pm.tensors.push_back(make_dense_bf16_tensor(g + "norm.weight", {DV}, rng, 0.02f, true));
                pm.tensors.push_back(make_dense_bf16_tensor(g + "out_proj.weight", {HV * DV, D}, rng));
            } else {
                const std::string a = p + "self_attn.";
                pm.tensors.push_back(make_dense_bf16_tensor(a + "q_proj.weight", {D, 2 * NH * HD}, rng));
                pm.tensors.push_back(make_dense_bf16_tensor(a + "k_proj.weight", {D, NKV * HD}, rng));
                pm.tensors.push_back(make_dense_bf16_tensor(a + "v_proj.weight", {D, NKV * HD}, rng));
                pm.tensors.push_back(make_dense_bf16_tensor(a + "q_norm.weight", {HD}, rng, 0.02f));
                pm.tensors.push_back(make_dense_bf16_tensor(a + "k_norm.weight", {HD}, rng, 0.02f));
                pm.tensors.push_back(make_dense_bf16_tensor(a + "o_proj.weight", {NH * HD, D}, rng));
            }
        }
        run_parsed_llm("qwen3_5", pm);
    }

    // 5. qwen4 (HC + GatedDeltaNet + QSA + SparseMoE with 3D MLX-affine quantized switch_mlp)
    {
        std::mt19937 rng(5);
        llmoo::io::ParsedModel pm;
        const int D = 256, HC = 2, LR = 64, NH = 2, NKV = 2, HD = 128, V = 64;
        const int HK = 2, DK = 64, HV = 4, DV = 64, CONV_DIM = HK * DK * 2 + HV * DV;
        const int IDX_NH = 2, IDX_HD = 128;
        const int E = 4, K_EXP = 2, INTER = 64;
        pm.cfg.arch = "qwen4_moe";
        pm.cfg.set("n_embd", D); pm.cfg.set("n_layer", 2);
        pm.cfg.set("n_head", NH); pm.cfg.set("n_head_kv", NKV); pm.cfg.set("head_dim", HD);
        pm.cfg.set("n_vocab", V); pm.cfg.set("n_ctx", 64);
        pm.cfg.set("rms_eps", 1e-6f); pm.cfg.set("rope_base", 10000000.0f);
        pm.cfg.set("partial_rotary_factor", 0.25f);
        pm.cfg.set("hc_count", HC); pm.cfg.set("hc_lowrank", LR);
        pm.cfg.set("linear_conv_kernel_dim", 4);
        pm.cfg.set("linear_num_key_heads", HK); pm.cfg.set("linear_key_head_dim", DK);
        pm.cfg.set("linear_num_value_heads", HV); pm.cfg.set("linear_value_head_dim", DV);
        pm.cfg.set("indexer_budget", 2048); pm.cfg.set("indexer_compress_ratio", 4);
        pm.cfg.set("indexer_head_dim", IDX_HD); pm.cfg.set("indexer_n_heads", IDX_NH); pm.cfg.set("indexer_kv_heads", 1);
        pm.cfg.set("num_experts", E); pm.cfg.set("num_experts_per_tok", K_EXP);
        pm.cfg.set("moe_intermediate_size", INTER); pm.cfg.set("shared_expert_intermediate_size", INTER);
        pm.cfg.set("norm_topk_prob", true);
        pm.cfg.set("tie_word_embeddings", false);
        pm.cfg.set("layer_types", std::vector<std::string>{"linear_attention", "full_attention"});
        pm.cfg.set("ple_layer_ids", std::vector<int>{});

        auto add_hc = [&](const std::string& pfx, bool has_inject) {
            pm.tensors.push_back(make_dense_bf16_tensor(pfx + ".hc_norm.weight", {HC * D}, rng, 0.02f));
            pm.tensors.push_back(make_mlx_affine_q8(pfx + ".input_mix_weight_down.weight", {HC * D, LR}, rng));
            pm.tensors.push_back(make_mlx_affine_q8(pfx + ".input_mix_weight_up.weight", {LR, HC * D}, rng));
            if (has_inject) {
                pm.tensors.push_back(make_dense_bf16_tensor(pfx + ".block_inject_weight.weight", {HC * D, HC}, rng));
            }
        };

        pm.tensors.push_back(make_dense_bf16_tensor("language_model.model.embed_tokens.weight", {D, V}, rng));
        pm.tensors.push_back(make_dense_bf16_tensor("language_model.lm_head.weight", {D, V}, rng));
        add_hc("language_model.model.hyper_connection_mixer", false);

        for (int l = 0; l < 2; ++l) {
            const std::string p = "language_model.model.layers." + std::to_string(l) + ".";
            add_hc(p + "attn_hyper_connection", true);
            add_hc(p + "mlp_hyper_connection", true);
            if (l == 0) {
                const std::string g = p + "linear_attn.";
                pm.tensors.push_back(make_mlx_affine_q8(g + "in_proj_qkv.weight", {D, CONV_DIM}, rng));
                pm.tensors.push_back(make_mlx_affine_q8(g + "in_proj_z.weight", {D, HV * DV}, rng));
                pm.tensors.push_back(make_mlx_affine_q8(g + "in_proj_b.weight", {D, HV}, rng));
                pm.tensors.push_back(make_mlx_affine_q8(g + "in_proj_a.weight", {D, HV}, rng));
                pm.tensors.push_back(make_dense_bf16_tensor(g + "conv1d.weight", {1, 4, CONV_DIM}, rng));
                pm.tensors.push_back(make_dense_f32_tensor(g + "A_log", {HV}, rng, 0.1f));
                pm.tensors.push_back(make_dense_f32_tensor(g + "dt_bias", {HV}, rng, 0.1f));
                pm.tensors.push_back(make_dense_bf16_tensor(g + "norm.weight", {DV}, rng, 0.02f, true));
                pm.tensors.push_back(make_mlx_affine_q8(g + "out_proj.weight", {HV * DV, D}, rng));
            } else {
                const std::string a = p + "self_attn.";
                pm.tensors.push_back(make_mlx_affine_q8(a + "q_proj.weight", {D, NH * HD * 2}, rng));
                pm.tensors.push_back(make_mlx_affine_q8(a + "k_proj.weight", {D, NKV * HD}, rng));
                pm.tensors.push_back(make_mlx_affine_q8(a + "v_proj.weight", {D, NKV * HD}, rng));
                pm.tensors.push_back(make_mlx_affine_q8(a + "indexer.index_qk_proj.weight", {D, (IDX_NH + 1) * IDX_HD}, rng));
                pm.tensors.push_back(make_dense_bf16_tensor(a + "q_norm.weight", {HD}, rng, 0.02f));
                pm.tensors.push_back(make_dense_bf16_tensor(a + "k_norm.weight", {HD}, rng, 0.02f));
                pm.tensors.push_back(make_dense_bf16_tensor(a + "indexer.q_layernorm.weight", {IDX_HD}, rng, 0.02f));
                pm.tensors.push_back(make_dense_bf16_tensor(a + "indexer.k_layernorm.weight", {IDX_HD}, rng, 0.02f));
                pm.tensors.push_back(make_mlx_affine_q8(a + "o_proj.weight", {NH * HD, D}, rng));
            }
            const std::string mp = p + "mlp.";
            pm.tensors.push_back(make_dense_bf16_tensor(mp + "gate.weight", {D, E}, rng));
            pm.tensors.push_back(make_mlx_affine_q8(mp + "switch_mlp.gate_proj.weight", {D, INTER, E}, rng));
            pm.tensors.push_back(make_mlx_affine_q8(mp + "switch_mlp.up_proj.weight", {D, INTER, E}, rng));
            pm.tensors.push_back(make_mlx_affine_q8(mp + "switch_mlp.down_proj.weight", {INTER, D, E}, rng));
            pm.tensors.push_back(make_mlx_affine_q8(mp + "shared_expert.gate_proj.weight", {D, INTER}, rng));
            pm.tensors.push_back(make_mlx_affine_q8(mp + "shared_expert.up_proj.weight", {D, INTER}, rng));
            pm.tensors.push_back(make_mlx_affine_q8(mp + "shared_expert.down_proj.weight", {INTER, D}, rng));
            pm.tensors.push_back(make_dense_bf16_tensor(mp + "shared_expert_gate.weight", {D, 1}, rng));
        }
        run_parsed_llm("qwen4", pm);
    }

    // 6. hunyuan
    {
        llmoo::ModelConfig cfg;
        cfg.arch = "hunyuan_v1_dense";
        cfg.set("n_embd", 64); cfg.set("n_ff", 128); cfg.set("n_layer", 2);
        cfg.set("n_head", 4); cfg.set("n_head_kv", 2); cfg.set("head_dim", 16);
        cfg.set("n_vocab", 64); cfg.set("n_ctx", 64);
        run_token_llm("hunyuan", cfg, 6);
    }

    // 7. llama
    {
        llmoo::ModelConfig cfg;
        cfg.arch = "llama";
        cfg.set("n_embd", 64); cfg.set("n_ff", 128); cfg.set("n_layer", 2);
        cfg.set("n_head", 4); cfg.set("n_head_kv", 2); cfg.set("head_dim", 16);
        cfg.set("n_vocab", 64); cfg.set("n_ctx", 64);
        run_token_llm("llama", cfg, 7);
    }

    // 8. llama2c (real stories260K.bin asset)
    {
        BenchRow row;
        row.arch = "llama2c";
        row.mode = "prefill+decode";
        const std::string bin_path = asset_path("web/assets/llama2c/stories260K.bin");
        ASSERT_TRUE(std::filesystem::exists(bin_path)) << "Missing " << bin_path;
        auto t0 = std::chrono::steady_clock::now();
        llmoo::Model m;
        ASSERT_TRUE(m.init(bin_path.c_str(), 128)) << m.last_error();
        auto t1 = std::chrono::steady_clock::now();
        row.compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::vector<int32_t> prompt = {1, 403, 407, 261, 378};
        std::vector<float> logits;
        m.reset_caches();
        auto tp0 = std::chrono::steady_clock::now();
        ASSERT_TRUE(m.forward_tokens(prompt, 0, logits));
        auto tp1 = std::chrono::steady_clock::now();
        row.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        verify_finite(logits, "llama2c");
        std::vector<int32_t> gen;
        auto td0 = std::chrono::steady_clock::now();
        ASSERT_TRUE(m.decode_greedy_steps(static_cast<int32_t>(argmax_vec(logits)), 5, 4, false, gen));
        auto td1 = std::chrono::steady_clock::now();
        row.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        ASSERT_EQ(gen.size(), 4u);
        row.out_elems = logits.size();
        row.ok        = true;
        rows.push_back(row);
    }

    // 9. gemma3
    {
        llmoo::ModelConfig cfg;
        cfg.arch = "gemma3";
        cfg.set("n_embd", 64); cfg.set("n_ff", 128); cfg.set("n_layer", 2);
        cfg.set("n_head", 4); cfg.set("n_head_kv", 2); cfg.set("head_dim", 16);
        cfg.set("n_vocab", 64); cfg.set("n_ctx", 64); cfg.set("sliding_window", 4);
        run_token_llm("gemma3", cfg, 9);
    }

    // 10. gemma4 (SWA Ring + Global Append + scaleless V-RMSNorm + softcap)
    {
        std::mt19937 rng(10);
        llmoo::io::ParsedModel pm;
        const int D = 64, FF = 128, NH = 4, NKV = 2, HD = 16, V = 64;
        pm.cfg.arch = "gemma4";
        pm.cfg.set("n_embd", D); pm.cfg.set("n_ff", FF); pm.cfg.set("n_layer", 2);
        pm.cfg.set("n_head", NH); pm.cfg.set("n_head_kv", NKV); pm.cfg.set("head_dim", HD);
        pm.cfg.set("n_vocab", V); pm.cfg.set("n_ctx", 64); pm.cfg.set("sliding_window", 4);
        pm.cfg.set("final_logit_softcapping", 30.0f);
        pm.tensors.push_back(make_dense_f32_tensor("token_embd.weight", {D, V}, rng));
        pm.tensors.push_back(make_dense_f32_tensor("output_norm.weight", {D}, rng, 0.0f, true));
        for (int l = 0; l < 2; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            pm.tensors.push_back(make_dense_f32_tensor(p + "attn_norm.weight", {D}, rng, 0.0f, true));
            pm.tensors.push_back(make_dense_f32_tensor(p + "attn_q.weight", {D, NH * HD}, rng));
            pm.tensors.push_back(make_dense_f32_tensor(p + "attn_k.weight", {D, NKV * HD}, rng));
            pm.tensors.push_back(make_dense_f32_tensor(p + "attn_v.weight", {D, NKV * HD}, rng));
            pm.tensors.push_back(make_dense_f32_tensor(p + "attn_q_norm.weight", {HD}, rng, 0.0f, true));
            pm.tensors.push_back(make_dense_f32_tensor(p + "attn_k_norm.weight", {HD}, rng, 0.0f, true));
            pm.tensors.push_back(make_dense_f32_tensor(p + "attn_output.weight", {NH * HD, D}, rng));
            pm.tensors.push_back(make_dense_f32_tensor(p + "post_attention_norm.weight", {D}, rng, 0.0f, true));
            pm.tensors.push_back(make_dense_f32_tensor(p + "ffn_norm.weight", {D}, rng, 0.0f, true));
            pm.tensors.push_back(make_dense_f32_tensor(p + "ffn_gate.weight", {D, FF}, rng));
            pm.tensors.push_back(make_dense_f32_tensor(p + "ffn_up.weight", {D, FF}, rng));
            pm.tensors.push_back(make_dense_f32_tensor(p + "ffn_down.weight", {FF, D}, rng));
            pm.tensors.push_back(make_dense_f32_tensor(p + "post_ffw_norm.weight", {D}, rng, 0.0f, true));
        }
        run_parsed_llm("gemma4", pm);
    }

    // 11. deepseek_mla
    {
        std::mt19937 rng(11);
        llmoo::io::ParsedModel pm;
        const int D = 64, FF = 128, NH = 4, NOPE = 8, ROPE = 8, HD = NOPE + ROPE, QDIM = NH * HD;
        const int KV_LORA = 32, Q_LORA = 32, V = 64;
        pm.cfg.arch = "deepseek2";
        pm.cfg.set("n_embd", D); pm.cfg.set("n_ff", FF); pm.cfg.set("n_layer", 2);
        pm.cfg.set("n_head", NH); pm.cfg.set("n_head_kv", NH); pm.cfg.set("head_dim", HD);
        pm.cfg.set("attention.kv_lora_rank", KV_LORA);
        pm.cfg.set("attention.q_lora_rank", Q_LORA);
        pm.cfg.set("attention.key_length_mla", NOPE);
        pm.cfg.set("rope.dimension_count", ROPE);
        pm.cfg.set("n_vocab", V); pm.cfg.set("n_ctx", 64);
        pm.tensors.push_back(make_dense_f32_tensor("token_embd.weight", {D, V}, rng));
        pm.tensors.push_back(make_dense_f32_tensor("output_norm.weight", {D}, rng, 0.0f, true));
        for (int l = 0; l < 2; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            pm.tensors.push_back(make_dense_f32_tensor(p + "attn_norm.weight", {D}, rng, 0.0f, true));
            pm.tensors.push_back(make_dense_f32_tensor(p + "attn_q_a.weight", {D, Q_LORA}, rng));
            pm.tensors.push_back(make_dense_f32_tensor(p + "attn_q_a_norm.weight", {Q_LORA}, rng, 0.0f, true));
            pm.tensors.push_back(make_dense_f32_tensor(p + "attn_q_b.weight", {Q_LORA, QDIM}, rng));
            pm.tensors.push_back(make_dense_f32_tensor(p + "attn_kv_a_mqa.weight", {D, KV_LORA + ROPE}, rng));
            pm.tensors.push_back(make_dense_f32_tensor(p + "attn_kv_a_norm.weight", {KV_LORA}, rng, 0.0f, true));
            pm.tensors.push_back(make_dense_f32_tensor(p + "attn_k_b.weight", {KV_LORA, QDIM}, rng));
            pm.tensors.push_back(make_dense_f32_tensor(p + "attn_v_b.weight", {KV_LORA, QDIM}, rng));
            pm.tensors.push_back(make_dense_f32_tensor(p + "attn_output.weight", {QDIM, D}, rng));
            pm.tensors.push_back(make_dense_f32_tensor(p + "ffn_norm.weight", {D}, rng, 0.0f, true));
            pm.tensors.push_back(make_dense_f32_tensor(p + "ffn_gate.weight", {D, FF}, rng));
            pm.tensors.push_back(make_dense_f32_tensor(p + "ffn_up.weight", {D, FF}, rng));
            pm.tensors.push_back(make_dense_f32_tensor(p + "ffn_down.weight", {FF, D}, rng));
        }
        run_parsed_llm("deepseek_mla", pm);
    }

    // 12. outetts
    {
        llmoo::ModelConfig cfg;
        cfg.arch = "outetts";
        cfg.set("n_embd", 64); cfg.set("n_ff", 128); cfg.set("n_layer", 2);
        cfg.set("n_head", 4); cfg.set("n_head_kv", 2); cfg.set("head_dim", 16);
        cfg.set("n_vocab", 64); cfg.set("n_ctx", 64);
        run_token_llm("outetts", cfg, 12);
    }

    // 13. codec_tts (built-in tiny_codec_tts.safetensors)
    {
        BenchRow row;
        row.arch = "codec_tts";
        row.mode = "forward_tokens";
        const std::string p = asset_path("web/assets/levels/tiny_codec_tts.safetensors");
        ASSERT_TRUE(std::filesystem::exists(p)) << "Missing " << p;
        auto t0 = std::chrono::steady_clock::now();
        llmoo::Model m;
        ASSERT_TRUE(m.init(p.c_str(), 64)) << m.last_error();
        auto t1 = std::chrono::steady_clock::now();
        row.compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::vector<float> mel;
        auto tp0 = std::chrono::steady_clock::now();
        ASSERT_TRUE(m.forward_tokens({1, 2, 3, 4, 5, 6}, 0, mel));
        auto tp1 = std::chrono::steady_clock::now();
        row.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        verify_finite(mel, "codec_tts");
        row.out_elems = mel.size();
        row.ok        = true;
        rows.push_back(row);
    }

    // 14. whisper (built-in tiny_whisper.safetensors)
    {
        BenchRow row;
        row.arch = "whisper";
        row.mode = "forward_batch";
        const std::string p = asset_path("web/assets/levels/tiny_whisper.safetensors");
        ASSERT_TRUE(std::filesystem::exists(p)) << "Missing " << p;
        auto t0 = std::chrono::steady_clock::now();
        llmoo::Model m;
        ASSERT_TRUE(m.init(p.c_str(), 64)) << m.last_error();
        auto t1 = std::chrono::steady_clock::now();
        row.compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const int n_mels = m.config().get_int("n_mels", 80);
        std::vector<float> mel(static_cast<size_t>(16 * n_mels), 0.15f);
        std::vector<float> logits;
        auto tp0 = std::chrono::steady_clock::now();
        ASSERT_TRUE(m.forward_batch(mel, 16, logits));
        auto tp1 = std::chrono::steady_clock::now();
        row.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        verify_finite(logits, "whisper");
        row.out_elems = logits.size();
        row.ok        = true;
        rows.push_back(row);
    }

    // 15. image_gen (built-in tiny_dit_art.safetensors)
    {
        BenchRow row;
        row.arch = "image_gen";
        row.mode = "forward_batch";
        const std::string p = asset_path("web/assets/levels/tiny_dit_art.safetensors");
        ASSERT_TRUE(std::filesystem::exists(p)) << "Missing " << p;
        auto t0 = std::chrono::steady_clock::now();
        llmoo::Model m;
        ASSERT_TRUE(m.init(p.c_str(), 64)) << m.last_error();
        auto t1 = std::chrono::steady_clock::now();
        row.compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const int in_d = m.config().get_int("input_dim", 16);
        std::vector<float> patches(static_cast<size_t>(16 * in_d), 0.1f);
        std::vector<float> rgb;
        auto tp0 = std::chrono::steady_clock::now();
        ASSERT_TRUE(m.forward_batch(patches, 16, rgb));
        auto tp1 = std::chrono::steady_clock::now();
        row.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        verify_finite(rgb, "image_gen");
        row.out_elems = rgb.size();
        row.ok        = true;
        rows.push_back(row);
    }

    // 16. qwen_vision
    {
        BenchRow row;
        row.arch = "qwen_vision";
        row.mode = "forward_batch";
        llmoo::ModelConfig cfg;
        cfg.arch = "qwen_vision";
        cfg.set("n_embd", 32); cfg.set("n_ff", 64); cfg.set("n_layer", 2);
        cfg.set("n_head", 4); cfg.set("head_dim", 8); cfg.set("n_vocab", 32);
        cfg.set("input_dim", 32);
        auto t0 = std::chrono::steady_clock::now();
        llmoo::Model m;
        ASSERT_TRUE(m.init_empty(cfg, 16)) << m.last_error();
        auto t1 = std::chrono::steady_clock::now();
        row.compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::vector<float> patches(16 * 32, 0.12f);
        std::vector<float> out;
        auto tp0 = std::chrono::steady_clock::now();
        ASSERT_TRUE(m.forward_batch(patches, 16, out));
        auto tp1 = std::chrono::steady_clock::now();
        row.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        verify_finite(out, "qwen_vision");
        row.out_elems = out.size();
        row.ok        = true;
        rows.push_back(row);
    }

    // 17. muse_glimmer
    {
        llmoo::ModelConfig cfg;
        cfg.arch = "muse_glimmer";
        cfg.set("n_embd", 64); cfg.set("n_ff", 128); cfg.set("n_layer", 4);
        cfg.set("n_head", 4); cfg.set("n_head_kv", 2); cfg.set("head_dim", 16);
        cfg.set("n_vocab", 64); cfg.set("n_ctx", 64); cfg.set("sliding_window", 4);
        cfg.set("rms_eps", 1e-5f); cfg.set("post_norm_eps", 1e-8f);
        run_token_llm("muse_glimmer", cfg, 17);
    }

    // 18. embedding
    {
        BenchRow row;
        row.arch = "embedding";
        row.mode = "forward_tokens";
        llmoo::ModelConfig cfg;
        cfg.arch = "embedding";
        cfg.set("n_embd", 64); cfg.set("n_ff", 128); cfg.set("n_layer", 2);
        cfg.set("n_head", 4); cfg.set("head_dim", 16);
        cfg.set("n_vocab", 64); cfg.set("n_ctx", 64);
        auto t0 = std::chrono::steady_clock::now();
        llmoo::Model m;
        ASSERT_TRUE(m.init_empty(cfg, 18)) << m.last_error();
        auto t1 = std::chrono::steady_clock::now();
        row.compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::vector<float> emb;
        auto tp0 = std::chrono::steady_clock::now();
        ASSERT_TRUE(m.forward_tokens({3, 7, 11, 15}, 0, emb));
        auto tp1 = std::chrono::steady_clock::now();
        row.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        verify_finite(emb, "embedding");
        ASSERT_EQ(emb.size(), 64u);
        double norm2 = 0.0;
        for (float v : emb) norm2 += static_cast<double>(v) * v;
        EXPECT_NEAR(std::sqrt(norm2), 1.0, 1e-3);
        row.out_elems = emb.size();
        row.ok        = true;
        rows.push_back(row);
    }

    // 19. mnist_mlp
    {
        BenchRow row;
        row.arch = "mnist_mlp";
        row.mode = "forward_batch";
        llmoo::ModelConfig cfg;
        cfg.arch = "mnist_mlp";
        cfg.set("in_dim", 64); cfg.set("hidden1", 32); cfg.set("hidden2", 16);
        cfg.set("out_dim", 10); cfg.set("n_cls", 10);
        auto t0 = std::chrono::steady_clock::now();
        llmoo::Model m;
        ASSERT_TRUE(m.init_empty(cfg, 19)) << m.last_error();
        auto t1 = std::chrono::steady_clock::now();
        row.compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::vector<float> xs(8 * 64, 0.25f);
        std::vector<float> out;
        auto tp0 = std::chrono::steady_clock::now();
        ASSERT_TRUE(m.forward_batch(xs, 8, out));
        auto tp1 = std::chrono::steady_clock::now();
        row.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        verify_finite(out, "mnist_mlp");
        ASSERT_EQ(out.size(), 80u);
        row.out_elems = out.size();
        row.ok        = true;
        rows.push_back(row);
    }

    ASSERT_EQ(rows.size(), 19u);
    std::printf("\n=== MLX All-19 arch/*.oom Execution & Timing Table ===\n");
    std::printf("%-16s %-15s %10s %10s %10s %8s %6s\n",
                "ARCH", "MODE", "COMPILE_MS", "FWD_MS", "DEC4_MS", "OUT_LEN", "STATUS");
    for (const auto& r : rows) {
        std::printf("%-16s %-15s %10.2f %10.2f %10.2f %8zu %6s\n",
                    r.arch.c_str(), r.mode.c_str(), r.compile_ms, r.prefill_ms, r.decode_ms,
                    r.out_elems, r.ok ? "PASS" : "FAIL");
        EXPECT_TRUE(r.ok);
    }
    std::printf("======================================================\n");
#endif
}

// ============================================================================
// Test 3: compiled_add_rmsnorm_ Eps Isolation Across Models + Dense Fusion Parity
//         + Post-Training Plan Invalidation Without Mutating F32 Weights
// ============================================================================
TEST(MlxAllModelsTest, RmsNormEpsIsolationDenseFusionParityAndTrainPreservation) {
#ifndef LLMOO_BACKEND_MLX
    GTEST_SKIP() << "Requires LLMOO_BACKEND_MLX";
#else
    // 1. Two models with different rms_eps loaded into the SAME MlxBackend instance
    auto shared_mlx = llmoo::create_backend();
    std::vector<float> logits_eps_small, logits_eps_large;
    for (float eps : {1e-6f, 0.25f, 1e-5f}) {
        llmoo::ModelConfig cfg;
        cfg.arch = "qwen2";
        cfg.set("n_embd", 32); cfg.set("n_ff", 64); cfg.set("n_layer", 2);
        cfg.set("n_head", 4); cfg.set("n_head_kv", 2); cfg.set("head_dim", 8);
        cfg.set("n_vocab", 32); cfg.set("n_ctx", 32);
        cfg.set("rms_eps", eps);

        std::vector<llmoo::ParamSpec> specs;
        std::string err;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().extract_param_specs("qwen2", cfg, specs, &err)) << err;

        llmoo::TensorShapeMap mlx_sh, cpu_sh;
        auto cpu_b = llmoo::create_cpu_backend();
        ASSERT_TRUE(shared_mlx->init_empty(cfg, specs, 42, mlx_sh));
        ASSERT_TRUE(cpu_b->init_empty(cfg, specs, 42, cpu_sh));

        llmoo::ModelIR ir;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().build("qwen2", cfg, mlx_sh, ir));
        llmoo::CompiledIR mlx_c, cpu_c;
        ASSERT_TRUE(llmoo::compile_ir(ir, cfg, mlx_sh, shared_mlx->capabilities(), mlx_c, &err)) << err;
        ASSERT_TRUE(llmoo::compile_ir(ir, cfg, cpu_sh, cpu_b->capabilities(), cpu_c, &err)) << err;
        ASSERT_TRUE(shared_mlx->init_caches(mlx_c));
        ASSERT_TRUE(cpu_b->init_caches(cpu_c));

        std::vector<float> mlx_out, cpu_out;
        ASSERT_TRUE(shared_mlx->execute(mlx_c, {1, 5, 9}, 0, mlx_out));
        ASSERT_TRUE(cpu_b->execute(cpu_c, {1, 5, 9}, 0, cpu_out));
        ASSERT_EQ(mlx_out.size(), cpu_out.size());
        float max_diff = 0.0f;
        for (size_t i = 0; i < mlx_out.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(mlx_out[i] - cpu_out[i]));
        }
        // qwen2.oom uses F16 KV cache on MLX vs F32 KV cache on CPU (~3e-3 expected KV rounding)
        EXPECT_LT(max_diff, 1e-2f) << "rms_eps=" << eps << " max_diff=" << max_diff;
        EXPECT_EQ(argmax_vec(mlx_out), argmax_vec(cpu_out)) << "rms_eps=" << eps;
        if (eps == 1e-6f) logits_eps_small = mlx_out;
        if (eps == 0.25f) logits_eps_large = mlx_out;
    }
    {
        float eps_delta = 0.0f;
        for (size_t i = 0; i < logits_eps_small.size(); ++i) {
            eps_delta = std::max(eps_delta, std::fabs(logits_eps_small[i] - logits_eps_large[i]));
        }
        EXPECT_GT(eps_delta, 0.1f) << "compiled_add_rmsnorm_ failed to update rms_eps across models!";
    }

    // 2. Dense F32 stories260K.bin MLX (with FusedDenseLinear + FusedResidualRmsNorm) vs CPU parity
    {
        const std::string bin_path = asset_path("web/assets/llama2c/stories260K.bin");
        ASSERT_TRUE(std::filesystem::exists(bin_path));
        llmoo::Model mlx_m;
        llmoo::Model cpu_m(llmoo::create_cpu_backend());
        ASSERT_TRUE(mlx_m.init(bin_path.c_str(), 128));
        ASSERT_TRUE(cpu_m.init(bin_path.c_str(), 128));

        const std::vector<int32_t> prompt = {1, 403, 407, 261, 378};
        std::vector<float> mlx_logits, cpu_logits;
        mlx_m.reset_caches();
        cpu_m.reset_caches();
        ASSERT_TRUE(mlx_m.forward_tokens(prompt, 0, mlx_logits));
        ASSERT_TRUE(cpu_m.forward_tokens(prompt, 0, cpu_logits));
        float max_diff = 0.0f;
        for (size_t i = 0; i < mlx_logits.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(mlx_logits[i] - cpu_logits[i]));
        }
        // llama2c.oom uses F16 KV cache on MLX vs F32 KV cache on CPU
        EXPECT_LT(max_diff, 1.5e-2f) << "stories260K prefill max_diff=" << max_diff;
        EXPECT_EQ(argmax_vec(mlx_logits), argmax_vec(cpu_logits));

        std::vector<int32_t> mlx_gen, cpu_gen;
        int32_t first = static_cast<int32_t>(argmax_vec(cpu_logits));
        ASSERT_TRUE(mlx_m.decode_greedy_steps(first, 5, 12, false, mlx_gen));
        ASSERT_TRUE(cpu_m.decode_greedy_steps(first, 5, 12, false, cpu_gen));
        EXPECT_EQ(mlx_gen, cpu_gen) << "stories260K decode token sequence diverged vs CPU";
    }

    // 3. Post-training plan invalidation: train_step_tokens must invalidate FusedDenseLinear caches
    {
        llmoo::ModelConfig cfg;
        cfg.arch = "llama";
        cfg.set("n_embd", 32); cfg.set("n_ff", 64); cfg.set("n_layer", 1);
        cfg.set("n_head", 4); cfg.set("n_head_kv", 2); cfg.set("head_dim", 8);
        cfg.set("n_vocab", 16); cfg.set("n_ctx", 32);

        std::vector<llmoo::ParamSpec> specs;
        std::string err;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().extract_param_specs("llama", cfg, specs, &err)) << err;

        auto b = llmoo::create_backend();
        llmoo::TensorShapeMap sh;
        ASSERT_TRUE(b->init_empty(cfg, specs, 99, sh));
        llmoo::ModelIR ir;
        ASSERT_TRUE(llmoo::ArchRegistry::instance().build("llama", cfg, sh, ir));
        llmoo::CompiledIR comp;
        ASSERT_TRUE(llmoo::compile_ir(ir, cfg, sh, b->capabilities(), comp, &err)) << err;
        ASSERT_TRUE(b->init_caches(comp));

        std::vector<float> before_logits, after_logits;
        ASSERT_TRUE(b->execute(comp, {1, 2, 3}, 0, before_logits));

        llmoo::TrainConfig tcfg;
        tcfg.lr = 5e-2f;
        llmoo::TrainMetrics tm{};
        ASSERT_TRUE(b->train_step_tokens(comp, {1, 2, 3, 4}, {2, 3, 4, 5}, tcfg, tm, 1.0f));

        b->reset_caches();
        ASSERT_TRUE(b->execute(comp, {1, 2, 3}, 0, after_logits));
        float delta = 0.0f;
        for (size_t i = 0; i < before_logits.size(); ++i) {
            delta = std::max(delta, std::fabs(before_logits[i] - after_logits[i]));
        }
        EXPECT_GT(delta, 1e-4f) << "Inference plan was not invalidated after train_step_tokens!";
    }
#endif
}

// ============================================================================
// Test 4: Zero-Inflation All-9 Native GGUF Formats (Q5_1, Q5_K, Q6_K, IQ4_XS),
//         Large-M NAX Prefill (64x32 + 64x64 BM128), Heterogeneous QKV,
//         Algebraic 4-Norm Sandwich Fusion, O(1) Ring KV Wrap-Around,
//         FusedLMHeadArgmax, and 100% Bitwise Determinism (max_abs_diff == 0)
// ============================================================================
TEST(MlxAllModelsTest, FastDecodeAllFormatsNaxPrefillHeterogeneousQkvAndDeterminism) {
#ifndef LLMOO_BACKEND_MLX
    GTEST_SKIP() << "Requires LLMOO_BACKEND_MLX";
#else
    auto fp16_to_f32 = [](uint16_t h) -> float {
        const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
        const uint32_t exp  = (h >> 10) & 0x1Fu;
        const uint32_t mant = h & 0x03FFu;
        uint32_t bits = 0;
        if (exp == 0u) {
            if (mant == 0u) {
                bits = sign;
            } else {
                uint32_t m = mant;
                int32_t e = -14;
                while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
                m &= 0x03FFu;
                bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
            }
        } else if (exp == 31u) {
            bits = sign | 0x7F800000u | (mant << 13);
        } else {
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float out = 0.0f;
        std::memcpy(&out, &bits, 4);
        return out;
    };

    auto quantize_q5_1 = [](const std::vector<float>& src) -> std::vector<uint8_t> {
        const size_t n_blk = src.size() / 32u;
        std::vector<uint8_t> out(n_blk * 24u, 0);
        for (size_t b = 0; b < n_blk; ++b) {
            float vmin = src[b * 32u], vmax = src[b * 32u];
            for (size_t i = 1; i < 32u; ++i) {
                vmin = std::min(vmin, src[b * 32u + i]);
                vmax = std::max(vmax, src[b * 32u + i]);
            }
            const float d  = (vmax - vmin) / 31.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint8_t* bp = out.data() + b * 24u;
            write_u16_le(bp + 0, f32_to_fp16(d));
            write_u16_le(bp + 2, f32_to_fp16(vmin));
            uint32_t qh = 0u;
            for (size_t j = 0; j < 16u; ++j) {
                int q0 = std::clamp(static_cast<int>(std::lround((src[b * 32u + j] - vmin) * id)), 0, 31);
                int q1 = std::clamp(static_cast<int>(std::lround((src[b * 32u + j + 16u] - vmin) * id)), 0, 31);
                bp[8u + j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                if (q0 & 0x10) qh |= (1u << j);
                if (q1 & 0x10) qh |= (1u << (j + 16u));
            }
            write_u32_le(bp + 4, qh);
        }
        return out;
    };

    static constexpr int8_t kIq4Nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    auto quantize_iq4_xs = [&](const std::vector<float>& src) -> std::vector<uint8_t> {
        const size_t n_sb = src.size() / 256u;
        std::vector<uint8_t> out(n_sb * 136u, 0);
        for (size_t sb = 0; sb < n_sb; ++sb) {
            const float* base = src.data() + sb * 256u;
            uint8_t* bp = out.data() + sb * 136u;
            float sub_max[8];
            float max_sub = 0.0f;
            for (int ib = 0; ib < 8; ++ib) {
                float am = 0.0f;
                for (int j = 0; j < 32; ++j) am = std::max(am, std::fabs(base[ib * 32 + j]));
                sub_max[ib] = am / 127.0f;
                max_sub = std::max(max_sub, sub_max[ib]);
            }
            const uint16_t d_bits = f32_to_fp16(max_sub / 31.0f);
            const float d = fp16_to_f32(d_bits);
            write_u16_le(bp + 0, d_bits);
            uint16_t sh = 0u;
            uint8_t* sl = bp + 4;
            uint8_t* qs = bp + 8;
            for (int ib = 0; ib < 8; ++ib) {
                // Exercise both positive and negative signed 6-bit sub-scales (ls - 32)
                int mag = (d > 0.0f) ? std::clamp(static_cast<int>(std::lround(sub_max[ib] / d)), 1, 31) : 0;
                int signed_ls = ((ib & 1) != 0) ? -mag : mag;
                uint32_t ls = static_cast<uint32_t>(std::clamp(signed_ls + 32, 0, 63));
                sl[ib >> 1] |= static_cast<uint8_t>((ls & 0x0Fu) << (4 * (ib & 1)));
                sh |= static_cast<uint16_t>(((ls >> 4) & 3u) << (2 * ib));
                const float dl = d * static_cast<float>(static_cast<int>(ls) - 32);
                auto best_idx = [&](float val) -> uint8_t {
                    uint8_t bi = 0;
                    float bd = 1e30f;
                    for (uint8_t k = 0; k < 16u; ++k) {
                        float err = std::fabs(dl * static_cast<float>(kIq4Nl[k]) - val);
                        if (err < bd) { bd = err; bi = k; }
                    }
                    return bi;
                };
                for (int j = 0; j < 16; ++j) {
                    uint8_t q0 = best_idx(base[ib * 32 + j]);
                    uint8_t q1 = best_idx(base[ib * 32 + j + 16]);
                    qs[ib * 16 + j] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
                }
            }
            write_u16_le(bp + 2, sh);
        }
        return out;
    };

    auto dequantize_iq4_xs_f32 = [&](const std::vector<uint8_t>& raw, size_t n_elems) -> std::vector<float> {
        std::vector<float> out(n_elems, 0.0f);
        const size_t n_sb = n_elems / 256u;
        for (size_t sb = 0; sb < n_sb; ++sb) {
            const uint8_t* bp = raw.data() + sb * 136u;
            const uint16_t d_bits = static_cast<uint16_t>(bp[0] | (static_cast<uint16_t>(bp[1]) << 8));
            const uint16_t sh     = static_cast<uint16_t>(bp[2] | (static_cast<uint16_t>(bp[3]) << 8));
            const float d = fp16_to_f32(d_bits);
            const uint8_t* sl = bp + 4;
            const uint8_t* qs = bp + 8;
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                    (((sh >> (2 * ib)) & 3u) << 4);
                const float dl = d * static_cast<float>(static_cast<int>(ls) - 32);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t q = qs[ib * 16 + j];
                    out[sb * 256u + ib * 32 + j]      = dl * static_cast<float>(kIq4Nl[q & 0x0Fu]);
                    out[sb * 256u + ib * 32 + j + 16] = dl * static_cast<float>(kIq4Nl[q >> 4]);
                }
            }
        }
        return out;
    };

    // ------------------------------------------------------------------------
    // Part A: Remaining 4 Native GGUF Formats (Q5_1, Q5_K, Q6_K, IQ4_XS)
    //         Completes 9/9 native zero-inflation coverage across Prefill + Fast Decode
    // ------------------------------------------------------------------------
    {
        struct ExtraQuantCase {
            const char* name;
            uint32_t    ggml_type;
            llmoo::DType dt;
            bool        use_f32_cpu_ref;
        };
        const ExtraQuantCase extra_cases[] = {
            {"Q5_1",   7,  llmoo::DType::Q5_1,   false},
            {"Q5_K",   13, llmoo::DType::Q5_K,   false},
            {"Q6_K",   14, llmoo::DType::Q6_K,   false},
            {"IQ4_XS", 23, llmoo::DType::IQ4_XS, true},
        };
        const int D = 256, FF = 256, NL = 2, NH = 4, NKV = 2, HD = 64, V = 64;
        const int QDIM = NH * HD, KVDIM = NKV * HD;
        const std::vector<int32_t> prompt = {2, 9, 17, 31};

        for (const auto& tc : extra_cases) {
            std::mt19937 rng(300 + tc.ggml_type);
            llmoo::ModelConfig cfg;
            cfg.arch = "qwen2";
            cfg.set("n_embd", D); cfg.set("n_ff", FF); cfg.set("n_layer", NL);
            cfg.set("n_head", NH); cfg.set("n_head_kv", NKV); cfg.set("head_dim", HD);
            cfg.set("n_vocab", V); cfg.set("rms_eps", 1e-6f); cfg.set("rope_base", 1000000.0f);

            std::vector<GgufRawTensorSpec> q_tensors, ref_tensors;
            auto add_q2d = [&](const std::string& nm, int64_t in_f, int64_t out_f) {
                auto f = make_random_vec(static_cast<size_t>(in_f * out_f), rng, 0.06f);
                std::vector<uint8_t> qb;
                if (tc.ggml_type == 7)       qb = quantize_q5_1(f);
                else if (tc.ggml_type == 13) qb = quantize_q5_k(f);
                else if (tc.ggml_type == 14) qb = quantize_q6_k(f);
                else                         qb = quantize_iq4_xs(f);
                q_tensors.push_back({nm, {in_f, out_f}, tc.ggml_type, qb});
                if (tc.use_f32_cpu_ref) {
                    auto dq = dequantize_iq4_xs_f32(qb, static_cast<size_t>(in_f * out_f));
                    ref_tensors.push_back({nm, {in_f, out_f}, 0, encode_f32(dq)});
                }
            };
            auto add_f1d = [&](const std::string& nm, int64_t len, bool ones) {
                std::vector<float> f = ones ? std::vector<float>(static_cast<size_t>(len), 1.0f)
                                            : make_random_vec(static_cast<size_t>(len), rng, 0.04f);
                auto bytes = encode_f32(f);
                q_tensors.push_back({nm, {len}, 0, bytes});
                if (tc.use_f32_cpu_ref) ref_tensors.push_back({nm, {len}, 0, bytes});
            };

            add_q2d("token_embd.weight", D, V);
            add_f1d("output_norm.weight", D, true);
            add_q2d("output.weight", D, V);
            for (int l = 0; l < NL; ++l) {
                const std::string p = "blk." + std::to_string(l) + ".";
                add_f1d(p + "attn_norm.weight", D, true);
                add_q2d(p + "attn_q.weight", D, QDIM);
                add_f1d(p + "attn_q.bias", QDIM, false);
                add_q2d(p + "attn_k.weight", D, KVDIM);
                add_f1d(p + "attn_k.bias", KVDIM, false);
                add_q2d(p + "attn_v.weight", D, KVDIM);
                add_f1d(p + "attn_v.bias", KVDIM, false);
                add_q2d(p + "attn_output.weight", QDIM, D);
                add_f1d(p + "ffn_norm.weight", D, true);
                add_q2d(p + "ffn_gate.weight", D, FF);
                add_q2d(p + "ffn_up.weight", D, FF);
                add_q2d(p + "ffn_down.weight", FF, D);
            }

            const std::string q_path   = std::string("/tmp/llmoo_mlx_fast_test_") + tc.name + ".gguf";
            const std::string ref_path = std::string("/tmp/llmoo_mlx_fast_test_") + tc.name + "_ref.gguf";
            ASSERT_TRUE(write_custom_gguf(q_path, cfg, q_tensors)) << tc.name;
            if (tc.use_f32_cpu_ref) {
                ASSERT_TRUE(write_custom_gguf(ref_path, cfg, ref_tensors)) << tc.name;
            }

            llmoo::Model mlx_m;
            llmoo::Model cpu_m(llmoo::create_cpu_backend());
            ASSERT_TRUE(mlx_m.init(q_path.c_str(), 128)) << tc.name << ": " << mlx_m.last_error();
            ASSERT_TRUE(cpu_m.init((tc.use_f32_cpu_ref ? ref_path : q_path).c_str(), 128))
                << tc.name << ": " << cpu_m.last_error();

            // Exact zero-inflation compressed weight bytes
            const auto rf_mlx = mlx_m.compute_roofline(16, 16);
            const size_t total_2d_elems =
                static_cast<size_t>(D * V) +
                static_cast<size_t>(NL) * static_cast<size_t>(D * QDIM + 2 * D * KVDIM + QDIM * D + 3 * D * FF);
            const size_t expected_quant_bytes =
                llmoo::dtype_nbytes(tc.dt, static_cast<size_t>(D)) +
                llmoo::dtype_nbytes(tc.dt, total_2d_elems) +
                static_cast<size_t>(D + NL * (2 * D + QDIM + 2 * KVDIM)) * 4u;
            EXPECT_EQ(rf_mlx.active_weight_bytes_per_tok, expected_quant_bytes)
                << tc.name << " zero-inflation weight bytes mismatch";

            // Prefill + 4-step forward_tokens parity
            std::vector<float> mlx_logits, cpu_logits;
            mlx_m.reset_caches();
            cpu_m.reset_caches();
            ASSERT_TRUE(mlx_m.forward_tokens(prompt, 0, mlx_logits));
            ASSERT_TRUE(cpu_m.forward_tokens(prompt, 0, cpu_logits));
            float prefill_diff = 0.0f;
            for (size_t i = 0; i < mlx_logits.size(); ++i) {
                ASSERT_TRUE(std::isfinite(mlx_logits[i]));
                prefill_diff = std::max(prefill_diff, std::fabs(mlx_logits[i] - cpu_logits[i]));
            }
            EXPECT_LE(prefill_diff, 0.08f) << tc.name << " prefill_diff=" << prefill_diff;
            const int first_tok = argmax_vec(cpu_logits);
            EXPECT_EQ(argmax_vec(mlx_logits), first_tok) << tc.name << " prefill top-1 mismatch";

            int32_t cur_tok = static_cast<int32_t>(first_tok);
            float decode_diff = 0.0f;
            for (int step = 0; step < 4; ++step) {
                const int n_past = static_cast<int>(prompt.size()) + step;
                ASSERT_TRUE(mlx_m.forward_tokens({cur_tok}, n_past, mlx_logits));
                ASSERT_TRUE(cpu_m.forward_tokens({cur_tok}, n_past, cpu_logits));
                for (size_t i = 0; i < mlx_logits.size(); ++i) {
                    ASSERT_TRUE(std::isfinite(mlx_logits[i]));
                    decode_diff = std::max(decode_diff, std::fabs(mlx_logits[i] - cpu_logits[i]));
                }
                EXPECT_EQ(argmax_vec(mlx_logits), argmax_vec(cpu_logits))
                    << tc.name << " decode step=" << step << " top-1 mismatch";
                cur_tok = static_cast<int32_t>(argmax_vec(cpu_logits));
            }
            EXPECT_LE(decode_diff, 0.08f) << tc.name << " decode_diff=" << decode_diff;

            // Direct Fast-Decode Engine (decode_greedy_steps) exact token parity vs CPU
            mlx_m.reset_caches();
            cpu_m.reset_caches();
            ASSERT_TRUE(mlx_m.forward_tokens(prompt, 0, mlx_logits));
            ASSERT_TRUE(cpu_m.forward_tokens(prompt, 0, cpu_logits));
            std::vector<int32_t> mlx_gen, cpu_gen;
            ASSERT_TRUE(mlx_m.decode_greedy_steps(static_cast<int32_t>(first_tok),
                                                  static_cast<int>(prompt.size()), 4, false, mlx_gen));
            ASSERT_TRUE(cpu_m.decode_greedy_steps(static_cast<int32_t>(first_tok),
                                                  static_cast<int>(prompt.size()), 4, false, cpu_gen));
            EXPECT_EQ(mlx_gen, cpu_gen) << tc.name << " fast-decode greedy sequence mismatch";

            std::printf("[ExtraQuantParity] %-8s active_bytes=%zu prefill_diff=%.5f decode_diff=%.5f greedy4=MATCH\n",
                        tc.name, rf_mlx.active_weight_bytes_per_tok, prefill_diff, decode_diff);

            std::filesystem::remove(q_path);
            if (tc.use_f32_cpu_ref) std::filesystem::remove(ref_path);
        }
    }

    // ------------------------------------------------------------------------
    // Part B: Heterogeneous Gemma-3 (Q5_0 Q/K/O/Gate/Up + Q8_0 V + Q4_K/Q6_K Down
    //         + Q8_0 Tied Embedding, FF=2560, sliding_window=72, M=70 NAX Prefill)
    //         Tests 64x32 + 64x64 BM128 NAX QMM, Heterogeneous FusedGgufQKV,
    //         1-Buffer Pair-Interleaved Q5_0, Algebraic 4-Norm Sandwich Prologue Fusion,
    //         O(1) Ring KV Wrap-Around, FusedLMHeadArgmax, & Bitwise Determinism!
    // ------------------------------------------------------------------------
    {
        const int D = 256, FF = 2560, NL = 2, NH = 4, NKV = 2, HD = 64, V = 128;
        const int QDIM = NH * HD, KVDIM = NKV * HD;
        const int SW = 72;
        std::mt19937 rng(2026);

        llmoo::ModelConfig cfg;
        cfg.arch = "gemma3";
        cfg.set("n_embd", D); cfg.set("n_ff", FF); cfg.set("n_layer", NL);
        cfg.set("n_head", NH); cfg.set("n_head_kv", NKV); cfg.set("head_dim", HD);
        cfg.set("n_vocab", V); cfg.set("sliding_window", SW);
        cfg.set("rms_eps", 1e-6f);
        cfg.set("swa_rope_base", 10000.0f);
        cfg.set("global_rope_base", 1000000.0f);

        std::vector<GgufRawTensorSpec> tensors;
        auto add_q50 = [&](const std::string& nm, int64_t in_f, int64_t out_f) {
            tensors.push_back({nm, {in_f, out_f}, 6, quantize_q5_0(make_random_vec(static_cast<size_t>(in_f * out_f), rng, 0.04f))});
        };
        auto add_q80 = [&](const std::string& nm, int64_t in_f, int64_t out_f) {
            tensors.push_back({nm, {in_f, out_f}, 8, quantize_q8_0(make_random_vec(static_cast<size_t>(in_f * out_f), rng, 0.04f))});
        };
        auto add_q4k = [&](const std::string& nm, int64_t in_f, int64_t out_f) {
            tensors.push_back({nm, {in_f, out_f}, 12, quantize_q4_k(make_random_vec(static_cast<size_t>(in_f * out_f), rng, 0.04f))});
        };
        auto add_q6k = [&](const std::string& nm, int64_t in_f, int64_t out_f) {
            tensors.push_back({nm, {in_f, out_f}, 14, quantize_q6_k(make_random_vec(static_cast<size_t>(in_f * out_f), rng, 0.04f))});
        };
        auto add_norm = [&](const std::string& nm, int64_t len) {
            // Non-uniform weights near 1.0 to thoroughly exercise 4-norm sandwich weighting
            auto w = make_random_vec(static_cast<size_t>(len), rng, 0.25f);
            for (float& x : w) x += 1.0f;
            tensors.push_back({nm, {len}, 0, encode_f32(w)});
        };

        add_q80("token_embd.weight", D, V);
        add_norm("output_norm.weight", D);
        for (int l = 0; l < NL; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_norm(p + "attn_norm.weight", D);
            add_q50(p + "attn_q.weight", D, QDIM);
            add_q50(p + "attn_k.weight", D, KVDIM);
            add_q80(p + "attn_v.weight", D, KVDIM); // Heterogeneous Q5_0 Q/K + Q8_0 V!
            add_norm(p + "attn_q_norm.weight", HD);
            add_norm(p + "attn_k_norm.weight", HD);
            add_q50(p + "attn_output.weight", QDIM, D);
            add_norm(p + "post_attention_norm.weight", D);
            add_norm(p + "ffn_norm.weight", D);
            add_q50(p + "ffn_gate.weight", D, FF);  // N=2560 -> triggers 64x64 BM128 NAX QMM!
            add_q50(p + "ffn_up.weight", D, FF);
            if (l == 0) add_q4k(p + "ffn_down.weight", FF, D);
            else        add_q6k(p + "ffn_down.weight", FF, D);
            add_norm(p + "post_ffw_norm.weight", D);
        }

        const std::string path = "/tmp/llmoo_mlx_fast_test_gemma3_het.gguf";
        ASSERT_TRUE(write_custom_gguf(path, cfg, tensors));

        llmoo::Model mlx_m;
        llmoo::Model cpu_m(llmoo::create_cpu_backend());
        ASSERT_TRUE(mlx_m.init(path.c_str(), 128)) << mlx_m.last_error();
        ASSERT_TRUE(cpu_m.init(path.c_str(), 128)) << cpu_m.last_error();

        // Exact zero-inflation weight byte count
        const auto rf_mlx = mlx_m.compute_roofline(16, 16);
        const size_t expected_g3_bytes =
            llmoo::dtype_nbytes(llmoo::DType::Q8_0, static_cast<size_t>(D)) +             // 1 embed row
            llmoo::dtype_nbytes(llmoo::DType::Q8_0, static_cast<size_t>(D * V)) +         // tied lm_head
            static_cast<size_t>(NL) * (
                llmoo::dtype_nbytes(llmoo::DType::Q5_0, static_cast<size_t>(D * QDIM + D * KVDIM + QDIM * D + 2 * D * FF)) +
                llmoo::dtype_nbytes(llmoo::DType::Q8_0, static_cast<size_t>(D * KVDIM))
            ) +
            llmoo::dtype_nbytes(llmoo::DType::Q4_K, static_cast<size_t>(FF * D)) +
            llmoo::dtype_nbytes(llmoo::DType::Q6_K, static_cast<size_t>(FF * D)) +
            static_cast<size_t>(D + NL * (4 * D + 2 * HD)) * 4u;
        EXPECT_EQ(rf_mlx.active_weight_bytes_per_tok, expected_g3_bytes);

        // Large-M = 70 (> 64) Prefill exercising BOTH 64x32 AND 64x64 BM128 NAX QMM paths
        std::vector<int32_t> long_prompt(70);
        for (int i = 0; i < 70; ++i) long_prompt[static_cast<size_t>(i)] = (i * 13 + 5) % V;

        std::vector<float> mlx_p1, mlx_p2, cpu_p;
        mlx_m.reset_caches();
        cpu_m.reset_caches();
        ASSERT_TRUE(mlx_m.forward_tokens(long_prompt, 0, mlx_p1));
        ASSERT_TRUE(cpu_m.forward_tokens(long_prompt, 0, cpu_p));
        float prefill_diff = 0.0f;
        for (size_t i = 0; i < mlx_p1.size(); ++i) {
            ASSERT_TRUE(std::isfinite(mlx_p1[i]));
            prefill_diff = std::max(prefill_diff, std::fabs(mlx_p1[i] - cpu_p[i]));
        }
        EXPECT_LE(prefill_diff, 0.12f) << "Gemma3 M=70 NAX prefill_diff=" << prefill_diff;
        const int first_tok = argmax_vec(cpu_p);
        EXPECT_EQ(argmax_vec(mlx_p1), first_tok);

        // 8-step forward_tokens decode wrapping past sliding_window=72 (pos=70..77)
        std::vector<std::vector<float>> mlx_dec1(8), mlx_dec2(8);
        std::vector<int32_t> mlx_fwd_toks;
        int32_t tok = static_cast<int32_t>(first_tok);
        float max_dec_diff = 0.0f;
        for (int step = 0; step < 8; ++step) {
            std::vector<float> cpu_d;
            ASSERT_TRUE(mlx_m.forward_tokens({tok}, 70 + step, mlx_dec1[static_cast<size_t>(step)]));
            ASSERT_TRUE(cpu_m.forward_tokens({tok}, 70 + step, cpu_d));
            for (size_t i = 0; i < cpu_d.size(); ++i) {
                max_dec_diff = std::max(max_dec_diff, std::fabs(mlx_dec1[static_cast<size_t>(step)][i] - cpu_d[i]));
            }
            const int m_top = argmax_vec(mlx_dec1[static_cast<size_t>(step)]);
            const int c_top = argmax_vec(cpu_d);
            EXPECT_EQ(m_top, c_top) << "Gemma3 ring-wrap step=" << step;
            mlx_fwd_toks.push_back(static_cast<int32_t>(m_top));
            tok = static_cast<int32_t>(c_top);
        }
        EXPECT_LE(max_dec_diff, 0.12f) << "Gemma3 ring-wrap max_dec_diff=" << max_dec_diff;

        // Bitwise Determinism Run 2 (Prefill + 8-step forward_tokens): max_abs_diff == 0.0f!
        mlx_m.reset_caches();
        ASSERT_TRUE(mlx_m.forward_tokens(long_prompt, 0, mlx_p2));
        float det_prefill_diff = 0.0f;
        for (size_t i = 0; i < mlx_p1.size(); ++i) {
            det_prefill_diff = std::max(det_prefill_diff, std::fabs(mlx_p1[i] - mlx_p2[i]));
        }
        EXPECT_EQ(det_prefill_diff, 0.0f) << "Gemma3 NAX prefill nondeterministic!";

        float det_decode_diff = 0.0f;
        tok = static_cast<int32_t>(first_tok);
        for (int step = 0; step < 8; ++step) {
            ASSERT_TRUE(mlx_m.forward_tokens({tok}, 70 + step, mlx_dec2[static_cast<size_t>(step)]));
            for (size_t i = 0; i < mlx_dec1[static_cast<size_t>(step)].size(); ++i) {
                det_decode_diff = std::max(det_decode_diff,
                                           std::fabs(mlx_dec1[static_cast<size_t>(step)][i] -
                                                     mlx_dec2[static_cast<size_t>(step)][i]));
            }
            tok = mlx_fwd_toks[static_cast<size_t>(step)];
        }
        EXPECT_EQ(det_decode_diff, 0.0f) << "Gemma3 fast-decode nondeterministic!";

        // Direct Single-Encoder Fast Decode (decode_greedy_steps) x2 vs forward_tokens vs CPU!
        std::vector<int32_t> fast_gen1, fast_gen2, cpu_gen;
        mlx_m.reset_caches();
        ASSERT_TRUE(mlx_m.forward_tokens(long_prompt, 0, mlx_p2));
        ASSERT_TRUE(mlx_m.decode_greedy_steps(static_cast<int32_t>(first_tok), 70, 8, false, fast_gen1));

        mlx_m.reset_caches();
        ASSERT_TRUE(mlx_m.forward_tokens(long_prompt, 0, mlx_p2));
        ASSERT_TRUE(mlx_m.decode_greedy_steps(static_cast<int32_t>(first_tok), 70, 8, false, fast_gen2));

        cpu_m.reset_caches();
        ASSERT_TRUE(cpu_m.forward_tokens(long_prompt, 0, cpu_p));
        ASSERT_TRUE(cpu_m.decode_greedy_steps(static_cast<int32_t>(first_tok), 70, 8, false, cpu_gen));

        EXPECT_EQ(fast_gen1, fast_gen2) << "Gemma3 decode_greedy_steps nondeterministic!";
        EXPECT_EQ(fast_gen1, mlx_fwd_toks) << "Gemma3 FusedLMHeadArgmax diverged from full logits!";
        EXPECT_EQ(fast_gen1, cpu_gen) << "Gemma3 decode_greedy_steps diverged from CPU!";

        std::printf("[Gemma3HetFastDecode] active_bytes=%zu M=70 prefill_diff=%.5f ring_wrap_diff=%.5f "
                    "det_prefill=%.1f det_decode=%.1f greedy8=EXACT\n",
                    rf_mlx.active_weight_bytes_per_tok, prefill_diff, max_dec_diff,
                    det_prefill_diff, det_decode_diff);
        std::filesystem::remove(path);
    }

    // ------------------------------------------------------------------------
    // Part C: Qwen2.5 Q8_0 (QKV Bias + ResRmsNorm Prologue Fusion + SwiGLU, M=70)
    //         Prefill + 6-step Decode Parity & 100% Bitwise Determinism (max_abs_diff == 0)
    // ------------------------------------------------------------------------
    {
        const int D = 256, FF = 512, NL = 2, NH = 4, NKV = 2, HD = 64, V = 128;
        const int QDIM = NH * HD, KVDIM = NKV * HD;
        std::mt19937 rng(4096);

        llmoo::ModelConfig cfg;
        cfg.arch = "qwen2";
        cfg.set("n_embd", D); cfg.set("n_ff", FF); cfg.set("n_layer", NL);
        cfg.set("n_head", NH); cfg.set("n_head_kv", NKV); cfg.set("head_dim", HD);
        cfg.set("n_vocab", V); cfg.set("rms_eps", 1e-6f); cfg.set("rope_base", 1000000.0f);

        std::vector<GgufRawTensorSpec> tensors;
        auto add_q80 = [&](const std::string& nm, int64_t in_f, int64_t out_f) {
            tensors.push_back({nm, {in_f, out_f}, 8, quantize_q8_0(make_random_vec(static_cast<size_t>(in_f * out_f), rng, 0.05f))});
        };
        auto add_f1d = [&](const std::string& nm, int64_t len, bool norm_w) {
            auto w = make_random_vec(static_cast<size_t>(len), rng, norm_w ? 0.20f : 0.05f);
            if (norm_w) for (float& x : w) x += 1.0f;
            tensors.push_back({nm, {len}, 0, encode_f32(w)});
        };

        add_q80("token_embd.weight", D, V);
        add_f1d("output_norm.weight", D, true);
        add_q80("output.weight", D, V);
        for (int l = 0; l < NL; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_f1d(p + "attn_norm.weight", D, true);
            add_q80(p + "attn_q.weight", D, QDIM);
            add_f1d(p + "attn_q.bias", QDIM, false);
            add_q80(p + "attn_k.weight", D, KVDIM);
            add_f1d(p + "attn_k.bias", KVDIM, false);
            add_q80(p + "attn_v.weight", D, KVDIM);
            add_f1d(p + "attn_v.bias", KVDIM, false);
            add_q80(p + "attn_output.weight", QDIM, D);
            add_f1d(p + "ffn_norm.weight", D, true);
            add_q80(p + "ffn_gate.weight", D, FF);
            add_q80(p + "ffn_up.weight", D, FF);
            add_q80(p + "ffn_down.weight", FF, D);
        }

        const std::string path = "/tmp/llmoo_mlx_fast_test_qwen2_q8.gguf";
        ASSERT_TRUE(write_custom_gguf(path, cfg, tensors));

        llmoo::Model mlx_m;
        llmoo::Model cpu_m(llmoo::create_cpu_backend());
        ASSERT_TRUE(mlx_m.init(path.c_str(), 128)) << mlx_m.last_error();
        ASSERT_TRUE(cpu_m.init(path.c_str(), 128)) << cpu_m.last_error();

        std::vector<int32_t> long_prompt(70);
        for (int i = 0; i < 70; ++i) long_prompt[static_cast<size_t>(i)] = (i * 7 + 3) % V;

        std::vector<float> p1, p2, cpu_p;
        mlx_m.reset_caches();
        cpu_m.reset_caches();
        ASSERT_TRUE(mlx_m.forward_tokens(long_prompt, 0, p1));
        ASSERT_TRUE(cpu_m.forward_tokens(long_prompt, 0, cpu_p));
        float prefill_diff = 0.0f;
        for (size_t i = 0; i < p1.size(); ++i) prefill_diff = std::max(prefill_diff, std::fabs(p1[i] - cpu_p[i]));
        EXPECT_LE(prefill_diff, 0.08f);
        const int first_tok = argmax_vec(cpu_p);
        EXPECT_EQ(argmax_vec(p1), first_tok);

        std::vector<int32_t> fast_gen1, fast_gen2, cpu_gen;
        ASSERT_TRUE(mlx_m.decode_greedy_steps(static_cast<int32_t>(first_tok), 70, 6, false, fast_gen1));
        ASSERT_TRUE(cpu_m.decode_greedy_steps(static_cast<int32_t>(first_tok), 70, 6, false, cpu_gen));

        mlx_m.reset_caches();
        ASSERT_TRUE(mlx_m.forward_tokens(long_prompt, 0, p2));
        float det_prefill = 0.0f;
        for (size_t i = 0; i < p1.size(); ++i) det_prefill = std::max(det_prefill, std::fabs(p1[i] - p2[i]));
        EXPECT_EQ(det_prefill, 0.0f) << "Qwen2 Q8_0 NAX prefill nondeterministic!";
        ASSERT_TRUE(mlx_m.decode_greedy_steps(static_cast<int32_t>(first_tok), 70, 6, false, fast_gen2));

        EXPECT_EQ(fast_gen1, fast_gen2) << "Qwen2 Q8_0 fast-decode nondeterministic!";
        EXPECT_EQ(fast_gen1, cpu_gen) << "Qwen2 Q8_0 fast-decode diverged from CPU!";

        std::printf("[Qwen2Q8FastDecode] M=70 prefill_diff=%.5f det_prefill=%.1f greedy6=EXACT\n",
                    prefill_diff, det_prefill);
        std::filesystem::remove(path);
    }
#endif
}

TEST(MlxAllModelsTest, FusedPrefillSplitKGqaAndRuntimeHooks) {
#ifndef LLMOO_BACKEND_MLX
    GTEST_SKIP() << "Only runs when built with LLMOO_BACKEND=MLX";
#else
    // Gemma-3-like mixed-quant model with K_ff=2048 & M=128 to exercise:
    //  - Double-buffered 32-col Fused Gate+Up GeGLU NAX QMM (Q5_0)
    //  - Split-K=4 NAX QMM (Q4_K & Q6_K on K=2048 -> N=256)
    //  - Fused Heterogeneous QKV NAX QMM (Q5_0 QK + Q8_0 V)
    //  - Direct Metal Prefill Causal Online Flash-GQA (HD=256 & HD=64)
    //  - Direct Metal Vectorized half4 Sandwich Norm (PostNormResPreNorm)
    const int D = 256, FF = 2048, NL = 2, NH = 4, NKV = 1, HD = 256, V = 128;
    const int QDIM = NH * HD, KVDIM = NKV * HD;
    std::mt19937 rng(98765);

    llmoo::ModelConfig cfg;
    cfg.arch = "gemma3";
    cfg.set("n_embd", D); cfg.set("n_ff", FF); cfg.set("n_layer", NL);
    cfg.set("n_head", NH); cfg.set("n_head_kv", NKV); cfg.set("head_dim", HD);
    cfg.set("n_vocab", V); cfg.set("rms_eps", 1e-6f);
    cfg.set("rope_base", 1000000.0f); cfg.set("rope_base_local", 10000.0f);
    cfg.set("sliding_window", 64); cfg.set("sliding_window_pattern", 2);
    cfg.set("final_logit_softcap", 0.0f);

    std::vector<GgufRawTensorSpec> tensors;
    auto add_q = [&](const std::string& nm, int64_t in_f, int64_t out_f, uint32_t gtype) {
        auto w = make_random_vec(static_cast<size_t>(in_f * out_f), rng, 0.03f);
        std::vector<uint8_t> raw;
        if (gtype == 6)       raw = quantize_q5_0(w);
        else if (gtype == 8)  raw = quantize_q8_0(w);
        else if (gtype == 12) raw = quantize_q4_k(w);
        else                  raw = quantize_q6_k(w);
        tensors.push_back({nm, {in_f, out_f}, gtype, std::move(raw)});
    };
    auto add_norm = [&](const std::string& nm, int64_t len) {
        auto w = make_random_vec(static_cast<size_t>(len), rng, 0.10f);
        tensors.push_back({nm, {len}, 0, encode_f32(w)});
    };

    add_q("token_embd.weight", D, V, 8);
    add_norm("output_norm.weight", D);
    for (int l = 0; l < NL; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_norm(p + "attn_norm.weight", D);
        add_norm(p + "attn_q_norm.weight", HD);
        add_norm(p + "attn_k_norm.weight", HD);
        add_norm(p + "post_attention_norm.weight", D);
        add_norm(p + "ffn_norm.weight", D);
        add_norm(p + "post_ffw_norm.weight", D);
        add_q(p + "attn_q.weight", D, QDIM, 6);
        add_q(p + "attn_k.weight", D, KVDIM, 6);
        add_q(p + "attn_v.weight", D, KVDIM, (l == 0) ? 8u : 6u); // layer 0 het Q5_0/Q8_0, layer 1 hom Q5_0
        add_q(p + "attn_output.weight", QDIM, D, 12);
        add_q(p + "ffn_gate.weight", D, FF, 6);
        add_q(p + "ffn_up.weight", D, FF, 6);
        add_q(p + "ffn_down.weight", FF, D, (l == 0) ? 12u : 14u); // Split-K Q4_K & Q6_K
    }

    const std::string path = "/tmp/llmoo_mlx_prefill_splitk_gqa_test.gguf";
    ASSERT_TRUE(write_custom_gguf(path, cfg, tensors));

    auto mlx_backend_owned = llmoo::create_backend();
    llmoo::Backend* mb     = mlx_backend_owned.get();
    llmoo::Model mlx_m(std::move(mlx_backend_owned));
    llmoo::Model cpu_m(llmoo::create_cpu_backend());
    ASSERT_TRUE(mlx_m.init(path.c_str(), 256)) << mlx_m.last_error();
    ASSERT_TRUE(cpu_m.init(path.c_str(), 256)) << cpu_m.last_error();

    // Prompt length M = 128 (> sliding_window=64 to test ring wrap + Split-K + HD=256 GQA!)
    std::vector<int32_t> prompt128(128);
    for (int i = 0; i < 128; ++i) prompt128[static_cast<size_t>(i)] = (i * 11 + 5) % V;

    std::vector<float> mlx_p1, mlx_p2, cpu_p;
    mlx_m.reset_caches();
    cpu_m.reset_caches();
    ASSERT_TRUE(mlx_m.forward_tokens(prompt128, 0, mlx_p1));
    ASSERT_TRUE(cpu_m.forward_tokens(prompt128, 0, cpu_p));
    ASSERT_EQ(mlx_p1.size(), cpu_p.size());

    float max_diff = 0.0f;
    for (size_t i = 0; i < mlx_p1.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(mlx_p1[i] - cpu_p[i]));
    }
    EXPECT_LE(max_diff, 0.08f) << "M=128 Split-K + GateUp + HD=256 Direct GQA parity diff=" << max_diff;
    EXPECT_EQ(argmax_vec(mlx_p1), argmax_vec(cpu_p));

    // Exact determinism across repeated M=128 prefills
    mlx_m.reset_caches();
    ASSERT_TRUE(mlx_m.forward_tokens(prompt128, 0, mlx_p2));
    float det_diff = 0.0f;
    for (size_t i = 0; i < mlx_p1.size(); ++i) {
        det_diff = std::max(det_diff, std::fabs(mlx_p1[i] - mlx_p2[i]));
    }
    EXPECT_EQ(det_diff, 0.0f);

    // Follow-up decode steps after M=128 prefill must also match CPU
    const int32_t first_tok = static_cast<int32_t>(argmax_vec(cpu_p));
    std::vector<int32_t> mlx_gen, cpu_gen;
    ASSERT_TRUE(mlx_m.decode_greedy_steps(first_tok, 128, 4, false, mlx_gen));
    ASSERT_TRUE(cpu_m.decode_greedy_steps(first_tok, 128, 4, false, cpu_gen));
    EXPECT_EQ(mlx_gen, cpu_gen);

#ifdef LLMOO_HAS_BACKEND_PLUGINS
    // Verify plugin-abi v1 runtime hooks on MlxBackend (telemetry, schedule overrides, filtered load, subgraph)
    ASSERT_NE(mb, nullptr);
    EXPECT_TRUE(mb->is_unified_memory());
    mb->set_profiling_enabled(true);
    mlx_m.reset_caches();
    std::vector<float> prof_logits;
    ASSERT_TRUE(mlx_m.forward_tokens(prompt128, 0, prof_logits));
    auto tele = mb->take_step_telemetry();
    EXPECT_FALSE(tele.empty());
    bool saw_native_quant = false;
    for (const auto& t : tele) {
        if (t.executed_dtype == llmoo::DType::Q5_0 || t.executed_dtype == llmoo::DType::Q4_K ||
            t.executed_dtype == llmoo::DType::Q6_K) {
            saw_native_quant = true;
        }
    }
    EXPECT_TRUE(saw_native_quant);
    mb->set_profiling_enabled(false);

    // Verify runtime schedule JSON toggling keeps numerical parity
    mb->set_runtime_schedule_json(R"({"prefill_fuse_gate_up":false,"prefill_qmm_splitk":1,"prefill_direct_gqa":false})");
    mlx_m.reset_caches();
    std::vector<float> fallback_logits;
    ASSERT_TRUE(mlx_m.forward_tokens(prompt128, 0, fallback_logits));
    float toggle_diff = 0.0f;
    for (size_t i = 0; i < mlx_p1.size(); ++i) {
        toggle_diff = std::max(toggle_diff, std::fabs(mlx_p1[i] - fallback_logits[i]));
    }
    EXPECT_LE(toggle_diff, 0.05f);
    mb->set_runtime_schedule_json(R"({"prefill_fuse_gate_up":true,"prefill_qmm_splitk":0,"prefill_direct_gqa":true})");
#else
    (void)mb;
#endif

    std::printf("[FusedPrefillSplitKGqa] M=128 HD=256 K_ff=2048 max_diff=%.5f det=%.1f greedy4=EXACT\n",
                max_diff, det_diff);
    std::filesystem::remove(path);
#endif
}

TEST(MlxAllModelsTest, FastPrefill8SgNaxInt8EmitSplitKvDecodeAndMultiStepBatch) {
#ifndef LLMOO_BACKEND_MLX
    GTEST_SKIP() << "Only runs when built with LLMOO_BACKEND=MLX";
#else
    // ------------------------------------------------------------------------
    // Part A: Qwen2.5-like Q8_0 (D=256, FF=4864, H=4, HKV=2, HD=64)
    //   Exercises:
    //   - IR-lookahead fused ResRmsNorm+Q8 (llmoo_res_rmsnorm_q8_batch)
    //   - 8-SG BM=128 parallel double-buffered INT8 NAX Gate+Up + fused Q8 emit (no Xsum)
    //   - Direct tensor_inline NAX Flash-GQA HD=64 (kStatic=true @ M=128, kStatic=false @ M=135)
    //   - Software-pipelined unroll-2 INT8 QKV & Linear (Split-K=4 on K=4864)
    //   - 16-lane 2-tok/SG HD=64 Decode GQA + multi-step single-encoder decode (20 steps > kChunk=8)
    // ------------------------------------------------------------------------
    {
        const int D = 256, FF = 4864, NL = 2, NH = 4, NKV = 2, HD = 64, V = 128;
        const int QDIM = NH * HD, KVDIM = NKV * HD;
        std::mt19937 rng(202601);

        llmoo::ModelConfig cfg;
        cfg.arch = "qwen2";
        cfg.set("n_embd", D); cfg.set("n_ff", FF); cfg.set("n_layer", NL);
        cfg.set("n_head", NH); cfg.set("n_head_kv", NKV); cfg.set("head_dim", HD);
        cfg.set("n_vocab", V); cfg.set("rms_eps", 1e-6f); cfg.set("rope_base", 1000000.0f);

        std::vector<GgufRawTensorSpec> tensors;
        auto add_q80 = [&](const std::string& nm, int64_t in_f, int64_t out_f) {
            tensors.push_back({nm, {in_f, out_f}, 8,
                               quantize_q8_0(make_random_vec(static_cast<size_t>(in_f * out_f), rng, 0.03f))});
        };
        auto add_f1d = [&](const std::string& nm, int64_t len, bool norm_w) {
            auto w = make_random_vec(static_cast<size_t>(len), rng, norm_w ? 0.15f : 0.03f);
            if (norm_w) for (float& x : w) x += 1.0f;
            tensors.push_back({nm, {len}, 0, encode_f32(w)});
        };

        add_q80("token_embd.weight", D, V);
        add_f1d("output_norm.weight", D, true);
        add_q80("output.weight", D, V);
        for (int l = 0; l < NL; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_f1d(p + "attn_norm.weight", D, true);
            add_q80(p + "attn_q.weight", D, QDIM);
            add_f1d(p + "attn_q.bias", QDIM, false);
            add_q80(p + "attn_k.weight", D, KVDIM);
            add_f1d(p + "attn_k.bias", KVDIM, false);
            add_q80(p + "attn_v.weight", D, KVDIM);
            add_f1d(p + "attn_v.bias", KVDIM, false);
            add_q80(p + "attn_output.weight", QDIM, D);
            add_f1d(p + "ffn_norm.weight", D, true);
            add_q80(p + "ffn_gate.weight", D, FF);
            add_q80(p + "ffn_up.weight", D, FF);
            add_q80(p + "ffn_down.weight", FF, D);
        }

        const std::string path = "/tmp/llmoo_mlx_test_q8_8sg_multistep.gguf";
        ASSERT_TRUE(write_custom_gguf(path, cfg, tensors));

        llmoo::Model mlx_m;
        llmoo::Model cpu_m(llmoo::create_cpu_backend());
        ASSERT_TRUE(mlx_m.init(path.c_str(), 256)) << mlx_m.last_error();
        ASSERT_TRUE(cpu_m.init(path.c_str(), 256)) << cpu_m.last_error();

        // Both aligned M=128 (kStatic=true) and unaligned M=135 (kStatic=false + BM=128 emit_q8 tail)
        for (int M : {128, 135}) {
            std::vector<int32_t> prompt(static_cast<size_t>(M));
            for (int i = 0; i < M; ++i) prompt[static_cast<size_t>(i)] = (i * 17 + 3) % V;

            std::vector<float> mlx_p1, mlx_p2, cpu_p;
            mlx_m.reset_caches();
            cpu_m.reset_caches();
            ASSERT_TRUE(mlx_m.forward_tokens(prompt, 0, mlx_p1));
            ASSERT_TRUE(cpu_m.forward_tokens(prompt, 0, cpu_p));
            float diff = 0.0f;
            for (size_t i = 0; i < mlx_p1.size(); ++i) {
                ASSERT_TRUE(std::isfinite(mlx_p1[i]));
                diff = std::max(diff, std::fabs(mlx_p1[i] - cpu_p[i]));
            }
            EXPECT_LE(diff, 0.12f) << "Q8_0 8sg+emit M=" << M << " prefill diff=" << diff;
            const int32_t first_tok = static_cast<int32_t>(argmax_vec(cpu_p));
            EXPECT_EQ(argmax_vec(mlx_p1), first_tok);

            // Multi-step single-encoder decode (20 steps -> crosses multiple kChunk=8 batches)
            std::vector<int32_t> batch_gen1, batch_gen2, fwd_gen, cpu_gen;
            ASSERT_TRUE(mlx_m.decode_greedy_steps(first_tok, M, 20, false, batch_gen1));
            ASSERT_TRUE(cpu_m.decode_greedy_steps(first_tok, M, 20, false, cpu_gen));

            // Compare against single-step forward_tokens and check exact determinism
            mlx_m.reset_caches();
            ASSERT_TRUE(mlx_m.forward_tokens(prompt, 0, mlx_p2));
            float det_p = 0.0f;
            for (size_t i = 0; i < mlx_p1.size(); ++i) det_p = std::max(det_p, std::fabs(mlx_p1[i] - mlx_p2[i]));
            EXPECT_EQ(det_p, 0.0f) << "Q8_0 8sg+emit M=" << M << " prefill nondeterministic!";

            int32_t cur = first_tok;
            for (int s = 0; s < 20; ++s) {
                std::vector<float> dl;
                ASSERT_TRUE(mlx_m.forward_tokens({cur}, M + s, dl));
                cur = static_cast<int32_t>(argmax_vec(dl));
                fwd_gen.push_back(cur);
            }

            mlx_m.reset_caches();
            ASSERT_TRUE(mlx_m.forward_tokens(prompt, 0, mlx_p2));
            ASSERT_TRUE(mlx_m.decode_greedy_steps(first_tok, M, 20, false, batch_gen2));

            EXPECT_EQ(batch_gen1, batch_gen2) << "Q8_0 multi-step decode nondeterministic!";
            EXPECT_EQ(batch_gen1, fwd_gen) << "Q8_0 multi-step decode diverged from single-step forward_tokens!";
            EXPECT_EQ(batch_gen1, cpu_gen) << "Q8_0 multi-step decode diverged from CPU!";
            std::printf("[Q8_8sgEmitMultiStep] M=%d prefill_diff=%.5f det=%.1f batch20=EXACT\n", M, diff, det_p);
        }
        std::filesystem::remove(path);
    }

    // ------------------------------------------------------------------------
    // Part B: Gemma-3-like Mixed-Quant (D=256, FF=6912, H=4, HKV=1, HD=256, SWA ring=256)
    //   Exercises:
    //   - 8-SG BM=128 parallel double-buffered FP16 NAX Gate+Up (Q5_0 @ M=192, gn*gm128=432 >= 8*40)
    //   - Direct tensor_inline NAX Flash-GQA HD=256 (ring=256 & global)
    //   - Q4_K 8-lane uchar4 nr1, Q6_K 16-lane nr2, Q5_0 half4 GateUp/QKV32 Decode GEMVs
    //   - Race-free Split-KV Flash-GQA HD=256 (kv_len >= 80) ACROSS sliding-window ring wrap (pos=246..265)!
    //   - Multi-step single-encoder decode (20 steps > kChunk=8) + exact bitwise determinism
    // ------------------------------------------------------------------------
    {
        const int D = 256, FF = 6912, NL = 2, NH = 4, NKV = 1, HD = 256, V = 128;
        const int QDIM = NH * HD, KVDIM = NKV * HD;
        std::mt19937 rng(202602);

        llmoo::ModelConfig cfg;
        cfg.arch = "gemma3";
        cfg.set("n_embd", D); cfg.set("n_ff", FF); cfg.set("n_layer", NL);
        cfg.set("n_head", NH); cfg.set("n_head_kv", NKV); cfg.set("head_dim", HD);
        cfg.set("n_vocab", V); cfg.set("rms_eps", 1e-6f);
        cfg.set("rope_base", 1000000.0f); cfg.set("rope_base_local", 10000.0f);
        cfg.set("sliding_window", 256); cfg.set("sliding_window_pattern", 2);
        cfg.set("final_logit_softcap", 0.0f);

        std::vector<GgufRawTensorSpec> tensors;
        auto add_q = [&](const std::string& nm, int64_t in_f, int64_t out_f, uint32_t gtype) {
            auto w = make_random_vec(static_cast<size_t>(in_f * out_f), rng, 0.025f);
            std::vector<uint8_t> raw;
            if (gtype == 6)       raw = quantize_q5_0(w);
            else if (gtype == 8)  raw = quantize_q8_0(w);
            else if (gtype == 12) raw = quantize_q4_k(w);
            else                  raw = quantize_q6_k(w);
            tensors.push_back({nm, {in_f, out_f}, gtype, std::move(raw)});
        };
        auto add_norm = [&](const std::string& nm, int64_t len) {
            auto w = make_random_vec(static_cast<size_t>(len), rng, 0.15f);
            for (float& x : w) x += 1.0f;
            tensors.push_back({nm, {len}, 0, encode_f32(w)});
        };

        add_q("token_embd.weight", D, V, 8);
        add_norm("output_norm.weight", D);
        for (int l = 0; l < NL; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_norm(p + "attn_norm.weight", D);
            add_norm(p + "attn_q_norm.weight", HD);
            add_norm(p + "attn_k_norm.weight", HD);
            add_norm(p + "post_attention_norm.weight", D);
            add_norm(p + "ffn_norm.weight", D);
            add_norm(p + "post_ffw_norm.weight", D);
            add_q(p + "attn_q.weight", D, QDIM, 6);
            add_q(p + "attn_k.weight", D, KVDIM, 6);
            add_q(p + "attn_v.weight", D, KVDIM, (l == 0) ? 8u : 6u);
            add_q(p + "attn_output.weight", QDIM, D, 12);
            add_q(p + "ffn_gate.weight", D, FF, 6);
            add_q(p + "ffn_up.weight", D, FF, 6);
            add_q(p + "ffn_down.weight", FF, D, (l == 0) ? 12u : 14u);
        }

        const std::string path = "/tmp/llmoo_mlx_test_g3_8sg_splitkv_ring.gguf";
        ASSERT_TRUE(write_custom_gguf(path, cfg, tensors));

        llmoo::Model mlx_m;
        llmoo::Model cpu_m(llmoo::create_cpu_backend());
        ASSERT_TRUE(mlx_m.init(path.c_str(), 512)) << mlx_m.last_error();
        ASSERT_TRUE(cpu_m.init(path.c_str(), 512)) << cpu_m.last_error();

        // M=246 (> 192 -> triggers 8-SG BM=128 FP16 Q5_0 GateUp + non-aligned kStatic=false HD=256 NAX GQA!),
        // then 20 decode steps (pos=246..265) crossing sliding_window=256 with Split-KV HD=256 active!
        const int M = 246;
        std::vector<int32_t> prompt(static_cast<size_t>(M));
        for (int i = 0; i < M; ++i) prompt[static_cast<size_t>(i)] = (i * 13 + 7) % V;

        std::vector<float> mlx_p1, mlx_p2, cpu_p;
        mlx_m.reset_caches();
        cpu_m.reset_caches();
        ASSERT_TRUE(mlx_m.forward_tokens(prompt, 0, mlx_p1));
        ASSERT_TRUE(cpu_m.forward_tokens(prompt, 0, cpu_p));
        float p_diff = 0.0f;
        for (size_t i = 0; i < mlx_p1.size(); ++i) {
            ASSERT_TRUE(std::isfinite(mlx_p1[i]));
            p_diff = std::max(p_diff, std::fabs(mlx_p1[i] - cpu_p[i]));
        }
        EXPECT_LE(p_diff, 0.12f) << "Gemma3 8-SG BM=128 M=246 prefill diff=" << p_diff;
        const int32_t first_tok = static_cast<int32_t>(argmax_vec(cpu_p));
        EXPECT_EQ(argmax_vec(mlx_p1), first_tok);

        // 20-step multi-chunk Split-KV decode crossing ring wrap (pos=246..265)
        std::vector<int32_t> batch_gen1, batch_gen2, fwd_gen, cpu_gen;
        ASSERT_TRUE(mlx_m.decode_greedy_steps(first_tok, M, 20, false, batch_gen1));
        ASSERT_TRUE(cpu_m.decode_greedy_steps(first_tok, M, 20, false, cpu_gen));

        // Single-step forward_tokens check + exact determinism across ring wrap
        std::vector<std::vector<float>> dec_logits1(20), dec_logits2(20);
        mlx_m.reset_caches();
        ASSERT_TRUE(mlx_m.forward_tokens(prompt, 0, mlx_p2));
        float det_p = 0.0f;
        for (size_t i = 0; i < mlx_p1.size(); ++i) det_p = std::max(det_p, std::fabs(mlx_p1[i] - mlx_p2[i]));
        EXPECT_EQ(det_p, 0.0f) << "Gemma3 8-SG BM=128 prefill nondeterministic!";

        int32_t cur = first_tok;
        for (int s = 0; s < 20; ++s) {
            ASSERT_TRUE(mlx_m.forward_tokens({cur}, M + s, dec_logits1[static_cast<size_t>(s)]));
            cur = static_cast<int32_t>(argmax_vec(dec_logits1[static_cast<size_t>(s)]));
            fwd_gen.push_back(cur);
        }

        // Determinism run 2 for single-step Split-KV decode logits + multi-step batch
        mlx_m.reset_caches();
        ASSERT_TRUE(mlx_m.forward_tokens(prompt, 0, mlx_p2));
        cur = first_tok;
        float det_d = 0.0f;
        for (int s = 0; s < 20; ++s) {
            ASSERT_TRUE(mlx_m.forward_tokens({cur}, M + s, dec_logits2[static_cast<size_t>(s)]));
            for (size_t i = 0; i < dec_logits1[static_cast<size_t>(s)].size(); ++i) {
                det_d = std::max(det_d, std::fabs(dec_logits1[static_cast<size_t>(s)][i] -
                                                  dec_logits2[static_cast<size_t>(s)][i]));
            }
            cur = fwd_gen[static_cast<size_t>(s)];
        }
        EXPECT_EQ(det_d, 0.0f) << "Gemma3 Split-KV ring-wrap decode nondeterministic!";

        mlx_m.reset_caches();
        ASSERT_TRUE(mlx_m.forward_tokens(prompt, 0, mlx_p2));
        ASSERT_TRUE(mlx_m.decode_greedy_steps(first_tok, M, 20, false, batch_gen2));

        EXPECT_EQ(batch_gen1, batch_gen2) << "Gemma3 multi-step Split-KV decode nondeterministic!";
        EXPECT_EQ(batch_gen1, fwd_gen) << "Gemma3 multi-step Split-KV decode diverged from single-step!";
        EXPECT_EQ(batch_gen1, cpu_gen) << "Gemma3 multi-step Split-KV decode diverged from CPU!";

        std::printf("[Gemma3_8sgSplitKvRing] M=%d prefill_diff=%.5f det_p=%.1f det_d=%.1f batch20_ringwrap=EXACT\n",
                    M, p_diff, det_p, det_d);
        std::filesystem::remove(path);
    }
#endif
}
