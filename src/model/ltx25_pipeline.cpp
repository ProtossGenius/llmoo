#include "llmoo/model/ltx25_pipeline.hpp"

#include "llmoo/ir/registry.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <unordered_map>

namespace llmoo {

namespace {

constexpr float kDistilledSigmas[9] = {
    1.0f, 0.99375f, 0.9875f, 0.98125f, 0.975f, 0.909375f, 0.725f, 0.421875f, 0.0f
};
constexpr float kStage2DistilledSigmas[4] = {
    0.909375f, 0.725f, 0.421875f, 0.0f
};

float bf16_to_f32_scalar(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float round_bf16_f32(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

float fp16_to_f32_scalar(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            u = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

bool read_safetensors_header(const std::string& path, nlohmann::json& out_hdr, uint64_t& out_data_base) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint64_t hdr_len = 0;
    ifs.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!ifs || hdr_len == 0 || hdr_len > (128ULL << 20)) return false;
    std::string raw(static_cast<size_t>(hdr_len), '\0');
    ifs.read(raw.data(), static_cast<std::streamsize>(hdr_len));
    if (!ifs) return false;
    out_hdr = nlohmann::json::parse(raw, nullptr, false);
    if (!out_hdr.is_object()) return false;
    out_data_base = 8ULL + hdr_len;
    return true;
}

bool read_safetensors_small_f32(const std::string& path, const std::string& key, std::vector<float>& out) {
    nlohmann::json hdr;
    uint64_t data_base = 0;
    if (!read_safetensors_header(path, hdr, data_base)) return false;
    if (!hdr.contains(key) || !hdr[key].is_object()) return false;
    const auto& entry = hdr[key];
    const std::string dt = entry.value("dtype", "");
    const auto& offs = entry["data_offsets"];
    if (!offs.is_array() || offs.size() != 2u) return false;
    const uint64_t beg = offs[0].get<uint64_t>();
    const uint64_t end = offs[1].get<uint64_t>();
    if (end <= beg) return false;
    const size_t nbytes = static_cast<size_t>(end - beg);
    std::vector<uint8_t> raw(nbytes);
    std::ifstream ifs(path, std::ios::binary);
    ifs.seekg(static_cast<std::streamoff>(data_base + beg), std::ios::beg);
    ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nbytes));
    if (!ifs) return false;
    if (dt == "F32") {
        const size_t n = nbytes / 4;
        out.resize(n);
        std::memcpy(out.data(), raw.data(), n * 4);
        return true;
    }
    if (dt == "BF16") {
        const size_t n = nbytes / 2;
        out.resize(n);
        const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32_scalar(src[i]);
        return true;
    }
    if (dt == "F16") {
        const size_t n = nbytes / 2;
        out.resize(n);
        const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) out[i] = fp16_to_f32_scalar(src[i]);
        return true;
    }
    return false;
}

bool read_f32_file(const std::string& path, std::vector<float>& out, std::string* err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Failed to open f32 file: " + path;
        return false;
    }
    const auto sz = ifs.tellg();
    if (sz <= 0 || (sz % 4) != 0) {
        if (err) *err = "Invalid f32 file size: " + path;
        return false;
    }
    out.resize(static_cast<size_t>(sz / 4));
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(out.data()), sz);
    return static_cast<bool>(ifs);
}

bool write_f32_file(const std::string& path, const std::vector<float>& data) {
    namespace fs = std::filesystem;
    if (fs::path(path).has_parent_path()) fs::create_directories(fs::path(path).parent_path());
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(float)));
    return static_cast<bool>(ofs);
}

// PixArtAlpha Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0)
std::vector<float> make_sinusoidal_256(const std::vector<float>& t_scaled) {
    const size_t M = t_scaled.size();
    std::vector<float> out(M * 256u);
    const double scale = -std::log(10000.0) / 128.0;
    for (size_t m = 0; m < M; ++m) {
        const float tv = t_scaled[m];
        for (int k = 0; k < 128; ++k) {
            const float freq = static_cast<float>(std::exp(scale * k));
            const float ang  = tv * freq;
            out[m * 256u + static_cast<size_t>(k)]         = std::cos(ang);
            out[m * 256u + static_cast<size_t>(128 + k)]   = std::sin(ang);
        }
    }
    return out;
}

// Transpose per-head RoPE [H, L, half] -> token-major [L, H * half] for APPLY_ROPE
std::vector<float> transpose_rope_hld_to_lhd(const float* src, int H, int L, int half) {
    std::vector<float> out(static_cast<size_t>(L) * static_cast<size_t>(H) * static_cast<size_t>(half));
    for (int l = 0; l < L; ++l) {
        float* dst_row = out.data() + static_cast<size_t>(l) * static_cast<size_t>(H * half);
        for (int h = 0; h < H; ++h) {
            const float* src_seg = src + (static_cast<size_t>(h) * L + l) * static_cast<size_t>(half);
            std::memcpy(dst_row + static_cast<size_t>(h) * static_cast<size_t>(half),
                        src_seg,
                        static_cast<size_t>(half) * sizeof(float));
        }
    }
    return out;
}

// Convert [C, T, H, W] -> patchified [T*H*W, C] (exact VideoLatentPatchifier(patch_size=1))
void ncthw_to_tokens(const float* src, int C, int T, int H, int W, float* dst) {
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                const int tok = (t * H + h) * W + w;
                float* d = dst + static_cast<size_t>(tok) * static_cast<size_t>(C);
                for (int c = 0; c < C; ++c) {
                    d[c] = src[((static_cast<size_t>(c) * T + t) * H + h) * W + w];
                }
            }
        }
    }
}

// Convert patchified [T*H*W, C] -> [C, T, H, W]
void tokens_to_ncthw(const float* src, int C, int T, int H, int W, float* dst) {
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                const int tok = (t * H + h) * W + w;
                const float* s = src + static_cast<size_t>(tok) * static_cast<size_t>(C);
                for (int c = 0; c < C; ++c) {
                    dst[((static_cast<size_t>(c) * T + t) * H + h) * W + w] = s[c];
                }
            }
        }
    }
}

// Audio [C=8, T_aud, F=16] -> patchified [T_aud, 128]
void audio_nctm_to_tokens(const float* src, int C, int T_aud, int F, float* dst) {
    const int D = C * F;
    for (int t = 0; t < T_aud; ++t) {
        float* d = dst + static_cast<size_t>(t) * static_cast<size_t>(D);
        for (int c = 0; c < C; ++c) {
            for (int f = 0; f < F; ++f) {
                d[c * F + f] = src[(static_cast<size_t>(c) * T_aud + t) * F + f];
            }
        }
    }
}

// Audio patchified [T_aud, 128] -> [C=8, T_aud, F=16]
void audio_tokens_to_nctm(const float* src, int C, int T_aud, int F, float* dst) {
    const int D = C * F;
    for (int t = 0; t < T_aud; ++t) {
        const float* s = src + static_cast<size_t>(t) * static_cast<size_t>(D);
        for (int c = 0; c < C; ++c) {
            for (int f = 0; f < F; ++f) {
                dst[(static_cast<size_t>(c) * T_aud + t) * F + f] = s[c * F + f];
            }
        }
    }
}

std::vector<float> slice_video_tail_ncthw(const std::vector<float>& src, int C, int T, int H, int W, int k) {
    k = std::min(k, T);
    std::vector<float> out(static_cast<size_t>(C) * k * H * W);
    const size_t hw = static_cast<size_t>(H) * W;
    const int t0 = T - k;
    for (int c = 0; c < C; ++c) {
        const float* sp = src.data() + (static_cast<size_t>(c) * T + t0) * hw;
        float*       dp = out.data() + (static_cast<size_t>(c) * k) * hw;
        std::memcpy(dp, sp, static_cast<size_t>(k) * hw * sizeof(float));
    }
    return out;
}

std::vector<float> slice_audio_tail_nctm(const std::vector<float>& src, int C, int T_aud, int F, int k) {
    k = std::min(k, T_aud);
    std::vector<float> out(static_cast<size_t>(C) * k * F);
    const int t0 = T_aud - k;
    for (int c = 0; c < C; ++c) {
        const float* sp = src.data() + (static_cast<size_t>(c) * T_aud + t0) * F;
        float*       dp = out.data() + (static_cast<size_t>(c) * k) * F;
        std::memcpy(dp, sp, static_cast<size_t>(k) * F * sizeof(float));
    }
    return out;
}

void crossfade_video_overlap_inplace(float* prev_tail, const float* next_overlap, int count, int H, int W) {
    const size_t frame_elems = static_cast<size_t>(H) * W * 3;
    for (int f = 0; f < count; ++f) {
        const float w   = static_cast<float>(f + 1) / static_cast<float>(count + 1);
        const float omw = 1.0f - w;
        float*       p  = prev_tail + static_cast<size_t>(f) * frame_elems;
        const float* q  = next_overlap + static_cast<size_t>(f) * frame_elems;
        for (size_t i = 0; i < frame_elems; ++i) {
            p[i] = omw * p[i] + w * q[i];
        }
    }
}

void compute_connector_1d_split_rope(int seq_len, int inner_dim, int heads,
                                     std::vector<float>& out_cos_lhd,
                                     std::vector<float>& out_sin_lhd) {
    constexpr double kTheta   = 10000.0;
    constexpr double kHalfPi  = 1.57079632679489661923;
    const int half = inner_dim / 2;
    const double max_pos = 4096.0;
    std::vector<double> indices(static_cast<size_t>(half));
    for (int k = 0; k < half; ++k) {
        const double frac = static_cast<double>(k) / static_cast<double>(std::max(1, half - 1));
        indices[static_cast<size_t>(k)] = std::pow(kTheta, frac) * kHalfPi;
    }
    out_cos_lhd.resize(static_cast<size_t>(seq_len) * static_cast<size_t>(half));
    out_sin_lhd.resize(static_cast<size_t>(seq_len) * static_cast<size_t>(half));
    (void)heads;
    for (int t = 0; t < seq_len; ++t) {
        const double s = (static_cast<double>(t) / max_pos) * 2.0 - 1.0;
        for (int k = 0; k < half; ++k) {
            const float ang = static_cast<float>(indices[static_cast<size_t>(k)]) * static_cast<float>(s);
            out_cos_lhd[static_cast<size_t>(t) * half + k] = std::cos(ang);
            out_sin_lhd[static_cast<size_t>(t) * half + k] = std::sin(ang);
        }
    }
}

} // namespace

Ltx25Pipeline::~Ltx25Pipeline() {
    release();
}

void Ltx25Pipeline::release() {
    dit_be_.reset();
    vae_be_.reset();
    up_be_.reset();
    te_be_.reset();
    dit_cir_   = CompiledIR{};
    vconn_cir_ = CompiledIR{};
    aconn_cir_ = CompiledIR{};
    vae_cir_   = CompiledIR{};
    up_cir_    = CompiledIR{};
    te_cir_    = CompiledIR{};
    dit_shapes_.clear();
    vae_shapes_.clear();
    up_shapes_.clear();
    te_shapes_.clear();
    vae_mean_.clear();
    vae_std_.clear();
    vconn_registers_.clear();
    aconn_registers_.clear();
    te_tok_ = ByteBpeTokenizer{};
    prompt_cache_.clear();
    has_vae_   = false;
    has_up_    = false;
    has_vconn_ = false;
    has_aconn_ = false;
    has_te_    = false;
}

std::string Ltx25Pipeline::backend_name() const {
    if (dit_be_) return dit_be_->name();
    if (vae_be_) return vae_be_->name();
    if (up_be_)  return up_be_->name();
    return "none";
}

int Ltx25Pipeline::audio_latent_frames_for_duration(double duration_sec) noexcept {
    constexpr double kAudioLatentFps = 16000.0 / (160.0 * 4.0);
    return std::max(1, static_cast<int>(std::round(duration_sec * kAudioLatentFps)));
}

void Ltx25Pipeline::compute_video_split_rope(int T, int H, int W, float fps,
                                             std::vector<float>& out_cos,
                                             std::vector<float>& out_sin,
                                             std::vector<float>& out_cross_cos,
                                             std::vector<float>& out_cross_sin) {
    constexpr double kTheta = 10000.0;
    constexpr double kHalfPi = 1.57079632679489661923;
    const int L = T * H * W;

    // 1. Video 3D RoPE: inner_dim = 4096, heads = 32, head_dim = 128, n_pos = 3
    {
        constexpr int kInner = 4096;
        constexpr int kHeads = 32;
        constexpr int kHalfHead = 64;
        constexpr int kExpectedFreqs = kInner / 2;
        constexpr int kNFreq = kInner / 6;
        constexpr int kPadSize = kExpectedFreqs - 3 * kNFreq;
        constexpr double kMaxPos[3] = {20.0, 2048.0, 2048.0};

        std::vector<double> indices(kNFreq);
        for (int k = 0; k < kNFreq; ++k) {
            const double frac = static_cast<double>(k) / static_cast<double>(kNFreq - 1);
            indices[static_cast<size_t>(k)] = std::pow(kTheta, frac) * kHalfPi;
        }

        out_cos.assign(static_cast<size_t>(kHeads) * L * kHalfHead, 1.0f);
        out_sin.assign(static_cast<size_t>(kHeads) * L * kHalfHead, 0.0f);

        std::vector<float> row_cos(kExpectedFreqs, 1.0f);
        std::vector<float> row_sin(kExpectedFreqs, 0.0f);

        for (int it = 0; it < T; ++it) {
            const double t_start = std::max(0.0, static_cast<double>(it * 8 - 7)) / static_cast<double>(fps);
            const double t_end   = std::max(0.0, static_cast<double>((it + 1) * 8 - 7)) / static_cast<double>(fps);
            const double t_mid   = 0.5 * (t_start + t_end);
            const double s_t     = (t_mid / kMaxPos[0]) * 2.0 - 1.0;

            for (int ih = 0; ih < H; ++ih) {
                const double h_mid = 0.5 * (static_cast<double>(ih * 32) + static_cast<double>((ih + 1) * 32));
                const double s_h   = (h_mid / kMaxPos[1]) * 2.0 - 1.0;

                for (int iw = 0; iw < W; ++iw) {
                    const double w_mid = 0.5 * (static_cast<double>(iw * 32) + static_cast<double>((iw + 1) * 32));
                    const double s_w   = (w_mid / kMaxPos[2]) * 2.0 - 1.0;

                    const double s_coord[3] = {s_t, s_h, s_w};
                    for (int p = 0; p < kPadSize; ++p) {
                        row_cos[p] = 1.0f;
                        row_sin[p] = 0.0f;
                    }
                    for (int k = 0; k < kNFreq; ++k) {
                        const float f = static_cast<float>(indices[static_cast<size_t>(k)]);
                        const int base = kPadSize + k * 3;
                        const float a0 = f * static_cast<float>(s_coord[0]);
                        const float a1 = f * static_cast<float>(s_coord[1]);
                        const float a2 = f * static_cast<float>(s_coord[2]);
                        row_cos[base + 0] = std::cos(a0);
                        row_sin[base + 0] = std::sin(a0);
                        row_cos[base + 1] = std::cos(a1);
                        row_sin[base + 1] = std::sin(a1);
                        row_cos[base + 2] = std::cos(a2);
                        row_sin[base + 2] = std::sin(a2);
                    }

                    const int tok = (it * H + ih) * W + iw;
                    for (int hd = 0; hd < kHeads; ++hd) {
                        const size_t dst_off = (static_cast<size_t>(hd) * L + tok) * kHalfHead;
                        std::memcpy(out_cos.data() + dst_off, row_cos.data() + hd * kHalfHead, kHalfHead * sizeof(float));
                        std::memcpy(out_sin.data() + dst_off, row_sin.data() + hd * kHalfHead, kHalfHead * sizeof(float));
                    }
                }
            }
        }
    }

    // 2. Video Cross-Modal 1D Temporal RoPE: inner_dim = 2048, heads = 32, head_dim = 64
    {
        constexpr int kInner = 2048;
        constexpr int kHeads = 32;
        constexpr int kHalfHead = 32;
        constexpr int kNFreq = kInner / 2;
        constexpr double kMaxPos = 20.0;

        std::vector<double> indices(kNFreq);
        for (int k = 0; k < kNFreq; ++k) {
            const double frac = static_cast<double>(k) / static_cast<double>(kNFreq - 1);
            indices[static_cast<size_t>(k)] = std::pow(kTheta, frac) * kHalfPi;
        }

        out_cross_cos.assign(static_cast<size_t>(kHeads) * L * kHalfHead, 1.0f);
        out_cross_sin.assign(static_cast<size_t>(kHeads) * L * kHalfHead, 0.0f);

        std::vector<float> row_cos(kNFreq);
        std::vector<float> row_sin(kNFreq);

        for (int it = 0; it < T; ++it) {
            const double t_start = std::max(0.0, static_cast<double>(it * 8 - 7)) / static_cast<double>(fps);
            const double t_end   = std::max(0.0, static_cast<double>((it + 1) * 8 - 7)) / static_cast<double>(fps);
            const double t_mid   = 0.5 * (t_start + t_end);
            const double s_t     = (t_mid / kMaxPos) * 2.0 - 1.0;

            for (int k = 0; k < kNFreq; ++k) {
                const float ang = static_cast<float>(indices[static_cast<size_t>(k)]) * static_cast<float>(s_t);
                row_cos[k] = std::cos(ang);
                row_sin[k] = std::sin(ang);
            }
            for (int ih = 0; ih < H; ++ih) {
                for (int iw = 0; iw < W; ++iw) {
                    const int tok = (it * H + ih) * W + iw;
                    for (int hd = 0; hd < kHeads; ++hd) {
                        const size_t dst_off = (static_cast<size_t>(hd) * L + tok) * kHalfHead;
                        std::memcpy(out_cross_cos.data() + dst_off, row_cos.data() + hd * kHalfHead, kHalfHead * sizeof(float));
                        std::memcpy(out_cross_sin.data() + dst_off, row_sin.data() + hd * kHalfHead, kHalfHead * sizeof(float));
                    }
                }
            }
        }
    }
}

void Ltx25Pipeline::compute_audio_split_rope(int T_aud,
                                             std::vector<float>& out_cos,
                                             std::vector<float>& out_sin) {
    constexpr double kTheta = 10000.0;
    constexpr double kHalfPi = 1.57079632679489661923;
    constexpr int kInner = 2048;
    constexpr int kHeads = 32;
    constexpr int kHalfHead = 32;
    constexpr int kNFreq = kInner / 2;
    constexpr double kMaxPos = 20.0;

    std::vector<double> indices(kNFreq);
    for (int k = 0; k < kNFreq; ++k) {
        const double frac = static_cast<double>(k) / static_cast<double>(kNFreq - 1);
        indices[static_cast<size_t>(k)] = std::pow(kTheta, frac) * kHalfPi;
    }

    out_cos.assign(static_cast<size_t>(kHeads) * T_aud * kHalfHead, 1.0f);
    out_sin.assign(static_cast<size_t>(kHeads) * T_aud * kHalfHead, 0.0f);

    std::vector<float> row_cos(kNFreq);
    std::vector<float> row_sin(kNFreq);
    auto time_sec = [](int idx) -> double {
        double mel = static_cast<double>(idx) * 4.0 + 1.0 - 4.0;
        if (mel < 0.0) mel = 0.0;
        return mel * 160.0 / 16000.0;
    };

    for (int it = 0; it < T_aud; ++it) {
        const double t_mid = 0.5 * (time_sec(it) + time_sec(it + 1));
        const double s_t   = (t_mid / kMaxPos) * 2.0 - 1.0;
        for (int k = 0; k < kNFreq; ++k) {
            const float ang = static_cast<float>(indices[static_cast<size_t>(k)]) * static_cast<float>(s_t);
            row_cos[k] = std::cos(ang);
            row_sin[k] = std::sin(ang);
        }
        for (int hd = 0; hd < kHeads; ++hd) {
            const size_t dst_off = (static_cast<size_t>(hd) * T_aud + it) * kHalfHead;
            std::memcpy(out_cos.data() + dst_off, row_cos.data() + hd * kHalfHead, kHalfHead * sizeof(float));
            std::memcpy(out_sin.data() + dst_off, row_sin.data() + hd * kHalfHead, kHalfHead * sizeof(float));
        }
    }
}

bool Ltx25Pipeline::load_dit(const std::string& dit_path,
                             const std::string& preferred_backend,
                             std::string*       out_err) {
    dit_be_.reset();
    has_vconn_ = false;
    has_aconn_ = false;
    av_ca_ts_mult_ = 1000.0f;

    const std::string pref = !preferred_backend.empty() ? preferred_backend : preferred_backend_;
    dit_be_ = pref.empty() ? create_backend() : create_backend(pref);
    if (!dit_be_) {
        if (out_err) *out_err = "Failed to create backend for LTX-2.5 DiT";
        return false;
    }

    // Read optional av_ca_timestep_scale_multiplier from safetensors metadata
    {
        nlohmann::json hdr;
        uint64_t dbase = 0;
        if (read_safetensors_header(dit_path, hdr, dbase) &&
            hdr.contains("__metadata__") && hdr["__metadata__"].is_object() &&
            hdr["__metadata__"].contains("config") && hdr["__metadata__"]["config"].is_string()) {
            auto j = nlohmann::json::parse(hdr["__metadata__"]["config"].get<std::string>(), nullptr, false);
            if (j.is_object() && j.contains("transformer")) {
                av_ca_ts_mult_ = j["transformer"].value("av_ca_timestep_scale_multiplier", 1000.0f);
            }
        }
    }

    VocabData vocab;
    if (!dit_be_->load_gguf(dit_path.c_str(), /*max_ctx=*/0, dit_cfg_, vocab, dit_shapes_)) {
        if (out_err) *out_err = "Failed to load LTX-2.5 DiT checkpoint: " + dit_path;
        dit_be_.reset();
        return false;
    }

    dit_cfg_.arch = "ltx2_5";
    dit_cfg_.set("arch", "ltx2_5");
    ModelIR ir;
    if (!ArchRegistry::instance().build("ltx2_5", dit_cfg_, dit_shapes_, ir)) {
        if (out_err) *out_err = "Failed to build arch/ltx2_5_video.oom IR";
        dit_be_.reset();
        return false;
    }
    std::string cerr;
    if (!compile_ir(ir, dit_cfg_, dit_shapes_, dit_be_->capabilities(), dit_cir_, &cerr)) {
        if (out_err) *out_err = "compile_ir(ltx2_5) failed: " + cerr;
        dit_be_.reset();
        return false;
    }
    if (!dit_be_->init_caches(dit_cir_)) {
        if (out_err) *out_err = "init_caches(ltx2_5) failed";
        dit_be_.reset();
        return false;
    }

    // Load learnable_registers for video [128, 4096] & audio [128, 2048] 1D connectors
    vconn_registers_.clear();
    aconn_registers_.clear();
    if (!read_safetensors_small_f32(dit_path, "model.diffusion_model.video_embeddings_connector.learnable_registers", vconn_registers_)) {
        (void)read_safetensors_small_f32(dit_path, "video_embeddings_connector.learnable_registers", vconn_registers_);
    }
    if (!read_safetensors_small_f32(dit_path, "model.diffusion_model.audio_embeddings_connector.learnable_registers", aconn_registers_)) {
        (void)read_safetensors_small_f32(dit_path, "audio_embeddings_connector.learnable_registers", aconn_registers_);
    }

    // Optionally compile embedded Video & Audio Embeddings Connectors sharing dit_be_
    if (dit_shapes_.count("video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight") > 0) {
        ModelConfig vc;
        vc.arch = "ltx2_5_connector";
        vc.set("is_audio", false);
        ModelIR vir;
        if (ArchRegistry::instance().build("ltx2_5_connector", vc, dit_shapes_, vir) &&
            compile_ir(vir, vc, dit_shapes_, dit_be_->capabilities(), vconn_cir_, nullptr)) {
            has_vconn_ = true;
        }
    }
    if (dit_shapes_.count("audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight") > 0) {
        ModelConfig ac;
        ac.arch = "ltx2_5_connector";
        ac.set("is_audio", true);
        ModelIR air;
        if (ArchRegistry::instance().build("ltx2_5_connector", ac, dit_shapes_, air) &&
            compile_ir(air, ac, dit_shapes_, dit_be_->capabilities(), aconn_cir_, nullptr)) {
            has_aconn_ = true;
        }
    }

    std::fprintf(stderr, "[llmoo-ltx25] Loaded %d-layer LTX-2.5 AV-DiT via arch/ltx2_5_video.oom on %s (ops=%zu)\n",
                 dit_cfg_.get_int("n_layer", 48), dit_be_->name(), dit_cir_.ir.ops.size());
    return true;
}

bool Ltx25Pipeline::load_video_vae(const std::string& vae_path,
                                   const std::string& preferred_backend,
                                   std::string*       out_err) {
    vae_be_.reset();
    has_vae_ = false;

    const std::string pref = !preferred_backend.empty() ? preferred_backend : preferred_backend_;
    vae_be_ = pref.empty() ? create_backend() : create_backend(pref);
    if (!vae_be_) {
        if (out_err) *out_err = "Failed to create backend for LTX-2.5 Video VAE";
        return false;
    }

    VocabData vocab;
    if (!vae_be_->load_gguf(vae_path.c_str(), /*max_ctx=*/0, vae_cfg_, vocab, vae_shapes_)) {
        if (out_err) *out_err = "Failed to load LTX-2.5 Video VAE checkpoint: " + vae_path;
        vae_be_.reset();
        return false;
    }

    // Read tiny 128-element per-channel stats for upsampler un-norm/re-norm wrapper
    vae_mean_.assign(128, 0.0f);
    vae_std_.assign(128, 1.0f);
    (void)read_safetensors_small_f32(vae_path, "per_channel_statistics.mean-of-means", vae_mean_);
    (void)read_safetensors_small_f32(vae_path, "per_channel_statistics.std-of-means", vae_std_);

    vae_cfg_.arch = "ltx2_5_vae";
    vae_cfg_.set("arch", "ltx2_5_vae");
    ModelIR ir;
    if (!ArchRegistry::instance().build("ltx2_5_vae", vae_cfg_, vae_shapes_, ir)) {
        if (out_err) *out_err = "Failed to build arch/ltx2_5_vae.oom IR";
        vae_be_.reset();
        return false;
    }
    std::string cerr;
    if (!compile_ir(ir, vae_cfg_, vae_shapes_, vae_be_->capabilities(), vae_cir_, &cerr)) {
        if (out_err) *out_err = "compile_ir(ltx2_5_vae) failed: " + cerr;
        vae_be_.reset();
        return false;
    }
    if (!vae_be_->init_caches(vae_cir_)) {
        if (out_err) *out_err = "init_caches(ltx2_5_vae) failed";
        vae_be_.reset();
        return false;
    }
    has_vae_ = true;
    return true;
}

bool Ltx25Pipeline::load_upsampler(const std::string& up_path,
                                   const std::string& preferred_backend,
                                   std::string*       out_err) {
    up_be_.reset();
    has_up_ = false;

    const std::string pref = !preferred_backend.empty() ? preferred_backend : preferred_backend_;
    up_be_ = pref.empty() ? create_backend() : create_backend(pref);
    if (!up_be_) {
        if (out_err) *out_err = "Failed to create backend for LTX-2.5 Upsampler";
        return false;
    }

    VocabData vocab;
    if (!up_be_->load_gguf(up_path.c_str(), /*max_ctx=*/0, up_cfg_, vocab, up_shapes_)) {
        if (out_err) *out_err = "Failed to load LTX-2.5 Upsampler checkpoint: " + up_path;
        up_be_.reset();
        return false;
    }

    up_cfg_.arch = "ltx2_5_upsampler";
    up_cfg_.set("arch", "ltx2_5_upsampler");
    ModelIR ir;
    if (!ArchRegistry::instance().build("ltx2_5_upsampler", up_cfg_, up_shapes_, ir)) {
        if (out_err) *out_err = "Failed to build arch/ltx2_5_upsampler.oom IR";
        up_be_.reset();
        return false;
    }
    std::string cerr;
    if (!compile_ir(ir, up_cfg_, up_shapes_, up_be_->capabilities(), up_cir_, &cerr)) {
        if (out_err) *out_err = "compile_ir(ltx2_5_upsampler) failed: " + cerr;
        up_be_.reset();
        return false;
    }
    if (!up_be_->init_caches(up_cir_)) {
        if (out_err) *out_err = "init_caches(ltx2_5_upsampler) failed";
        up_be_.reset();
        return false;
    }
    has_up_ = true;
    return true;
}

bool Ltx25Pipeline::load_text_encoder(const std::string& te_path,
                                      const std::string& preferred_backend,
                                      std::string*       out_err) {
    te_be_.reset();
    has_te_ = false;
    te_shapes_.clear();
    te_cir_ = CompiledIR{};
    te_tok_ = ByteBpeTokenizer{};
    te_bos_id_ = 2;
    prompt_cache_.clear();

    // 1. Extract embedded tokenizer_json (U8 blob) and bos_token_id from safetensors header
    {
        nlohmann::json hdr;
        uint64_t data_base = 0;
        if (!read_safetensors_header(te_path, hdr, data_base)) {
            if (out_err) *out_err = "Failed to read LTX-2.5 text encoder header: " + te_path;
            return false;
        }
        if (hdr.contains("__metadata__") && hdr["__metadata__"].is_object() &&
            hdr["__metadata__"].contains("gemma_config") && hdr["__metadata__"]["gemma_config"].is_string()) {
            auto gcfg = nlohmann::json::parse(hdr["__metadata__"]["gemma_config"].get<std::string>(), nullptr, false);
            if (gcfg.is_object()) {
                if (gcfg.contains("text_config") && gcfg["text_config"].is_object() &&
                    gcfg["text_config"].contains("bos_token_id") && gcfg["text_config"]["bos_token_id"].is_number_integer()) {
                    te_bos_id_ = gcfg["text_config"]["bos_token_id"].get<int32_t>();
                } else if (gcfg.contains("bos_token_id") && gcfg["bos_token_id"].is_number_integer()) {
                    te_bos_id_ = gcfg["bos_token_id"].get<int32_t>();
                }
            }
        }
        if (hdr.contains("tokenizer_json") && hdr["tokenizer_json"].is_object() &&
            hdr["tokenizer_json"].contains("data_offsets")) {
            const auto& offs = hdr["tokenizer_json"]["data_offsets"];
            const uint64_t beg = offs[0].get<uint64_t>();
            const uint64_t end = offs[1].get<uint64_t>();
            if (end > beg) {
                const size_t nbytes = static_cast<size_t>(end - beg);
                const std::string tok_cache = "/tmp/llmoo_ltx25_gemma4_tokenizer.json";
                std::error_code ec;
                bool need_extract = !std::filesystem::exists(tok_cache, ec) ||
                                    std::filesystem::file_size(tok_cache, ec) != nbytes;
                if (need_extract) {
                    std::ifstream ifs(te_path, std::ios::binary);
                    ifs.seekg(static_cast<std::streamoff>(data_base + beg), std::ios::beg);
                    std::string buf(nbytes, '\0');
                    ifs.read(buf.data(), static_cast<std::streamsize>(nbytes));
                    if (ifs) {
                        std::ofstream ofs(tok_cache, std::ios::binary | std::ios::trunc);
                        ofs.write(buf.data(), static_cast<std::streamsize>(nbytes));
                    }
                }
                if (!te_tok_.load_hf_tokenizer_json(tok_cache)) {
                    if (out_err) *out_err = "Failed to load embedded Gemma4 tokenizer_json from " + te_path;
                    return false;
                }
            }
        }
        if (te_tok_.empty()) {
            const auto parent = std::filesystem::path(te_path).parent_path();
            if (!te_tok_.load_hf_tokenizer_json(parent.string())) {
                if (out_err) *out_err = "No Gemma4 tokenizer found in " + te_path;
                return false;
            }
        }
    }

    // 2. Load Gemma4-12B + FeatureExtractorV2 weights via unified Backend + arch/ltx2_5_text_encoder.oom
    const std::string pref = !preferred_backend.empty() ? preferred_backend : preferred_backend_;
    te_be_ = pref.empty() ? create_backend() : create_backend(pref);
    if (!te_be_) {
        if (out_err) *out_err = "Failed to create backend for LTX-2.5 Text Encoder";
        return false;
    }

    VocabData vocab;
    if (!te_be_->load_gguf(te_path.c_str(), /*max_ctx=*/0, te_cfg_, vocab, te_shapes_)) {
        if (out_err) *out_err = "Failed to load LTX-2.5 Text Encoder checkpoint: " + te_path;
        te_be_.reset();
        return false;
    }

    te_cfg_.arch = "ltx2_5_text_encoder";
    te_cfg_.set("arch", "ltx2_5_text_encoder");
    // Override generic safetensors heuristic (which assumes head_dim=128) with exact Gemma4-12B dims
    te_cfg_.set("n_embd", 3840);
    te_cfg_.set("n_layer", 48);
    te_cfg_.set("n_vocab", 262144);
    te_cfg_.set("n_ff", 15360);
    te_cfg_.set("n_head", 16);
    te_cfg_.set("swa_kv", 8);
    te_cfg_.set("swa_hd", 256);
    te_cfg_.set("glo_kv", 1);
    te_cfg_.set("glo_hd", 512);
    te_cfg_.set("head_dim", 256);
    te_cfg_.set("n_head_kv", 8);
    ModelIR ir;
    if (!ArchRegistry::instance().build("ltx2_5_text_encoder", te_cfg_, te_shapes_, ir)) {
        if (out_err) *out_err = "Failed to build arch/ltx2_5_text_encoder.oom IR";
        te_be_.reset();
        return false;
    }
    std::string cerr;
    if (!compile_ir(ir, te_cfg_, te_shapes_, te_be_->capabilities(), te_cir_, &cerr)) {
        if (out_err) *out_err = "compile_ir(ltx2_5_text_encoder) failed: " + cerr;
        te_be_.reset();
        return false;
    }
    te_cir_.prefill_last_token_slice_op = -1;
    if (!te_be_->init_caches(te_cir_)) {
        if (out_err) *out_err = "init_caches(ltx2_5_text_encoder) failed";
        te_be_.reset();
        return false;
    }
    has_te_ = true;
    std::fprintf(stderr, "[llmoo-ltx25] Loaded Gemma4-12B Text Encoder via arch/ltx2_5_text_encoder.oom on %s (ops=%zu, bos=%d)\n",
                 te_be_->name(), te_cir_.ir.ops.size(), te_bos_id_);
    return true;
}

bool Ltx25Pipeline::encode_prompt(const std::string&  prompt,
                                  std::vector<float>& out_v_ctx,
                                  std::vector<float>& out_a_ctx,
                                  std::string*        out_err) {
    if (!te_be_ || !has_te_ || te_cir_.ir.ops.empty()) {
        if (out_err) *out_err = "LTX-2.5 Text Encoder not loaded";
        return false;
    }
    if (!dit_be_ || !has_vconn_ || !has_aconn_) {
        if (out_err) *out_err = "LTX-2.5 DiT connectors not loaded";
        return false;
    }

    auto trim_ws = [](const std::string& s) {
        size_t a = 0;
        while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
        size_t b = s.size();
        while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
        return s.substr(a, b - a);
    };
    const std::string trimmed = trim_ws(prompt);

    for (auto it = prompt_cache_.begin(); it != prompt_cache_.end(); ++it) {
        if (it->prompt == trimmed &&
            it->v_ctx.size() == 1024u * 4096u &&
            it->a_ctx.size() == 1024u * 2048u) {
            out_v_ctx = it->v_ctx;
            out_a_ctx = it->a_ctx;
            return true;
        }
    }

    // Exact LTXGemmaTokenizer semantics: strip -> encode without EOS -> ensure leading BOS (2) -> truncate to 1024
    std::vector<int32_t> ids = te_tok_.encode(String(trimmed), /*allow_bos=*/false);
    if (ids.empty() || ids[0] != te_bos_id_) {
        ids.insert(ids.begin(), te_bos_id_);
    }
    if (ids.size() > 1024u) {
        ids.resize(1024u);
    }
    const int n_valid = static_cast<int>(ids.size());

    // Precompute Gemma4 Global Proportional RoPE (head_dim=512, partial_rotary_factor=0.25 -> 64 angles, theta=1e6)
    constexpr int kGloHalf = 256;
    constexpr int kGloAngles = 64;
    constexpr int kGloHeads = 16;
    double inv_freq[kGloHalf];
    for (int k = 0; k < kGloHalf; ++k) {
        inv_freq[k] = (k < kGloAngles) ? std::pow(1000000.0, -2.0 * static_cast<double>(k) / 512.0) : 0.0;
    }
    std::vector<float> glo_k_cos(static_cast<size_t>(n_valid) * kGloHalf);
    std::vector<float> glo_k_sin(static_cast<size_t>(n_valid) * kGloHalf);
    std::vector<float> glo_q_cos(static_cast<size_t>(n_valid) * kGloHeads * kGloHalf);
    std::vector<float> glo_q_sin(static_cast<size_t>(n_valid) * kGloHeads * kGloHalf);
    for (int t = 0; t < n_valid; ++t) {
        float* kc = glo_k_cos.data() + static_cast<size_t>(t) * kGloHalf;
        float* ks = glo_k_sin.data() + static_cast<size_t>(t) * kGloHalf;
        for (int k = 0; k < kGloHalf; ++k) {
            const double ang = static_cast<double>(t) * inv_freq[k];
            kc[k] = static_cast<float>(std::cos(ang));
            ks[k] = static_cast<float>(std::sin(ang));
        }
        float* qc = glo_q_cos.data() + static_cast<size_t>(t) * kGloHeads * kGloHalf;
        float* qs = glo_q_sin.data() + static_cast<size_t>(t) * kGloHeads * kGloHalf;
        for (int h = 0; h < kGloHeads; ++h) {
            std::memcpy(qc + static_cast<size_t>(h) * kGloHalf, kc, kGloHalf * sizeof(float));
            std::memcpy(qs + static_cast<size_t>(h) * kGloHalf, ks, kGloHalf * sizeof(float));
        }
    }

    std::unordered_map<std::string, std::vector<float>> in_slots, out_slots;
    in_slots["glo_q_cos"] = std::move(glo_q_cos);
    in_slots["glo_q_sin"] = std::move(glo_q_sin);
    in_slots["glo_k_cos"] = std::move(glo_k_cos);
    in_slots["glo_k_sin"] = std::move(glo_k_sin);

    const int n_ops = static_cast<int>(te_cir_.ir.ops.size());
    if (!te_be_->execute_subgraph(te_cir_, 0, n_ops, ids, /*n_past=*/0, in_slots, out_slots)) {
        if (out_err) *out_err = "LTX-2.5 Gemma4 text encoder execute_subgraph failed";
        return false;
    }

    const auto it_v = out_slots.find("logits");
    const auto it_a = out_slots.find("logits_1");
    if (it_v == out_slots.end() || it_a == out_slots.end() ||
        it_v->second.size() != static_cast<size_t>(n_valid) * 4096u ||
        it_a->second.size() != static_cast<size_t>(n_valid) * 2048u) {
        if (out_err) *out_err = "LTX-2.5 Gemma4 text encoder output slot size mismatch";
        return false;
    }

    // Pad [N_valid .. 1023] with Embeddings1DConnector.learnable_registers[i % 128]
    constexpr int kSeqLen = 1024;
    std::vector<float> v_pad(static_cast<size_t>(kSeqLen) * 4096u, 0.0f);
    std::vector<float> a_pad(static_cast<size_t>(kSeqLen) * 2048u, 0.0f);
    for (int t = 0; t < n_valid; ++t) {
        const float* vs = it_v->second.data() + static_cast<size_t>(t) * 4096u;
        float*       vd = v_pad.data() + static_cast<size_t>(t) * 4096u;
        for (int d = 0; d < 4096; ++d) vd[d] = round_bf16_f32(vs[d]);
        const float* as = it_a->second.data() + static_cast<size_t>(t) * 2048u;
        float*       ad = a_pad.data() + static_cast<size_t>(t) * 2048u;
        for (int d = 0; d < 2048; ++d) ad[d] = round_bf16_f32(as[d]);
    }
    const bool has_vreg = (vconn_registers_.size() == 128u * 4096u);
    const bool has_areg = (aconn_registers_.size() == 128u * 2048u);
    for (int t = n_valid; t < kSeqLen; ++t) {
        const size_t r = static_cast<size_t>(t % 128);
        if (has_vreg) {
            std::memcpy(v_pad.data() + static_cast<size_t>(t) * 4096u,
                        vconn_registers_.data() + r * 4096u,
                        4096u * sizeof(float));
        }
        if (has_areg) {
            std::memcpy(a_pad.data() + static_cast<size_t>(t) * 2048u,
                        aconn_registers_.data() + r * 2048u,
                        2048u * sizeof(float));
        }
    }

    out_v_ctx.resize(static_cast<size_t>(kSeqLen) * 4096u);
    out_a_ctx.resize(static_cast<size_t>(kSeqLen) * 2048u);
    if (!run_connectors(v_pad.data(), a_pad.data(), kSeqLen, out_v_ctx.data(), out_a_ctx.data(), out_err)) {
        return false;
    }

    if (prompt_cache_.size() >= 8u) {
        prompt_cache_.erase(prompt_cache_.begin());
    }
    prompt_cache_.push_back(PromptCacheEntry{trimmed, out_v_ctx, out_a_ctx});
    return true;
}

bool Ltx25Pipeline::init(const Ltx25ModelPaths& paths,
                         const std::string&     preferred_backend,
                         std::string*           out_err) {
    release();
    preferred_backend_ = preferred_backend;

    const auto t0 = std::chrono::steady_clock::now();
    if (!paths.dit_path.empty()) {
        std::fprintf(stderr, "[llmoo-ltx25] Loading DiT (%s)...\n", paths.dit_path.c_str());
        if (!load_dit(paths.dit_path, preferred_backend, out_err)) {
            release();
            return false;
        }
    }
    if (!paths.video_vae_path.empty()) {
        std::fprintf(stderr, "[llmoo-ltx25] Loading Conv3D Video VAE (%s)...\n", paths.video_vae_path.c_str());
        if (!load_video_vae(paths.video_vae_path, preferred_backend, out_err)) {
            release();
            return false;
        }
    }
    if (!paths.upsampler_path.empty()) {
        std::fprintf(stderr, "[llmoo-ltx25] Loading Latent Spatial Upsampler x2 (%s)...\n", paths.upsampler_path.c_str());
        if (!load_upsampler(paths.upsampler_path, preferred_backend, out_err)) {
            release();
            return false;
        }
    }
    if (!paths.text_encoder_path.empty()) {
        std::fprintf(stderr, "[llmoo-ltx25] Loading Gemma4-12B Text Encoder (%s)...\n", paths.text_encoder_path.c_str());
        if (!load_text_encoder(paths.text_encoder_path, preferred_backend, out_err)) {
            release();
            return false;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "[llmoo-ltx25] READY in %.2fs on %s (100%% .oom + unified Backend)\n",
                 std::chrono::duration<double>(t1 - t0).count(),
                 backend_name().c_str());
    return true;
}

bool Ltx25Pipeline::dit_step(const Ltx25StepParams& p, std::string* out_err) {
    if (!dit_be_ || dit_cir_.ir.ops.empty()) {
        if (out_err) *out_err = "LTX-2.5 DiT not loaded";
        return false;
    }

    const int Lv = p.l_vid;
    const int La = p.l_aud;
    const int Lt = p.l_txt;

    bool v_carry = false;
    std::vector<float> v_idx(static_cast<size_t>(Lv), 0.0f);
    if (p.v_timesteps) {
        for (int i = 0; i < Lv; ++i) {
            if (p.v_timesteps[i] <= 0.0f) { v_carry = true; break; }
        }
        if (v_carry) {
            for (int i = 0; i < Lv; ++i) v_idx[static_cast<size_t>(i)] = (p.v_timesteps[i] > 0.0f) ? 1.0f : 0.0f;
        }
    }

    bool a_carry = false;
    std::vector<float> a_idx(static_cast<size_t>(La), 0.0f);
    if (p.a_timesteps) {
        for (int i = 0; i < La; ++i) {
            if (p.a_timesteps[i] <= 0.0f) { a_carry = true; break; }
        }
        if (a_carry) {
            for (int i = 0; i < La; ++i) a_idx[static_cast<size_t>(i)] = (p.a_timesteps[i] > 0.0f) ? 1.0f : 0.0f;
        }
    }

    const std::vector<float> v_tvals = v_carry ? std::vector<float>{0.0f, p.v_sigma * 1000.0f}
                                               : std::vector<float>{p.v_sigma * 1000.0f};
    const std::vector<float> a_tvals = a_carry ? std::vector<float>{0.0f, p.a_sigma * 1000.0f}
                                               : std::vector<float>{p.a_sigma * 1000.0f};
    const std::vector<float> a2v_tvals = v_carry ? std::vector<float>{p.a_sigma * av_ca_ts_mult_, p.a_sigma * av_ca_ts_mult_}
                                                 : std::vector<float>{p.a_sigma * av_ca_ts_mult_};
    const std::vector<float> v2a_tvals = a_carry ? std::vector<float>{p.v_sigma * av_ca_ts_mult_, p.v_sigma * av_ca_ts_mult_}
                                                 : std::vector<float>{p.v_sigma * av_ca_ts_mult_};

    std::vector<float> kf_mask(static_cast<size_t>(Lv), 0.0f);
    const int kfn = std::clamp(static_cast<int>(p.first_frame_toks), 0, Lv);
    for (int i = 0; i < kfn; ++i) kf_mask[static_cast<size_t>(i)] = 1.0f;

    std::unordered_map<std::string, std::vector<float>> in_slots, out_slots;
    in_slots["inputs"]     = std::vector<float>(p.v_lat, p.v_lat + static_cast<size_t>(Lv) * 128);
    in_slots["a_lat"]      = std::vector<float>(p.a_lat, p.a_lat + static_cast<size_t>(La) * 128);
    in_slots["v_ctx"]      = std::vector<float>(p.v_ctx, p.v_ctx + static_cast<size_t>(Lt) * 4096);
    in_slots["a_ctx"]      = std::vector<float>(p.a_ctx, p.a_ctx + static_cast<size_t>(Lt) * 2048);
    in_slots["v_tsin"]     = make_sinusoidal_256(v_tvals);
    in_slots["a_tsin"]     = make_sinusoidal_256(a_tvals);
    in_slots["vp_tsin"]    = make_sinusoidal_256({p.v_sigma * 1000.0f});
    in_slots["ap_tsin"]    = make_sinusoidal_256({p.a_sigma * 1000.0f});
    in_slots["a2v_g_tsin"] = make_sinusoidal_256(a2v_tvals);
    in_slots["v2a_g_tsin"] = make_sinusoidal_256(v2a_tvals);
    in_slots["v_idx"]      = std::move(v_idx);
    in_slots["a_idx"]      = std::move(a_idx);
    in_slots["kf_mask"]    = std::move(kf_mask);
    in_slots["v_cos"]      = transpose_rope_hld_to_lhd(p.v_cos, 32, Lv, 64);
    in_slots["v_sin"]      = transpose_rope_hld_to_lhd(p.v_sin, 32, Lv, 64);
    in_slots["v_xcos"]     = transpose_rope_hld_to_lhd(p.v_cross_cos, 32, Lv, 32);
    in_slots["v_xsin"]     = transpose_rope_hld_to_lhd(p.v_cross_sin, 32, Lv, 32);
    in_slots["a_cos"]      = transpose_rope_hld_to_lhd(p.a_cos, 32, La, 32);
    in_slots["a_sin"]      = transpose_rope_hld_to_lhd(p.a_sin, 32, La, 32);
    in_slots["a_xcos"]     = transpose_rope_hld_to_lhd(p.a_cross_cos, 32, La, 32);
    in_slots["a_xsin"]     = transpose_rope_hld_to_lhd(p.a_cross_sin, 32, La, 32);

    const int n_ops = static_cast<int>(dit_cir_.ir.ops.size());
    if (!dit_be_->execute_subgraph(dit_cir_, 0, n_ops, {}, 0, in_slots, out_slots)) {
        if (out_err) *out_err = "LTX-2.5 DiT execute_subgraph failed";
        return false;
    }
    const auto it_v = out_slots.find("logits");
    const auto it_a = out_slots.find("logits_1");
    if (it_v == out_slots.end() || it_a == out_slots.end() ||
        it_v->second.size() != static_cast<size_t>(Lv) * 128 ||
        it_a->second.size() != static_cast<size_t>(La) * 128) {
        if (out_err) *out_err = "LTX-2.5 DiT output slot size mismatch";
        return false;
    }
    std::memcpy(p.out_v_vel, it_v->second.data(), it_v->second.size() * sizeof(float));
    std::memcpy(p.out_a_vel, it_a->second.data(), it_a->second.size() * sizeof(float));
    return true;
}

bool Ltx25Pipeline::dit_euler_loop(const Ltx25LoopParams& p, std::string* out_err) {
    const int Lv = p.l_vid;
    const int La = p.l_aud;
    const bool use_cfg = (p.cfg_scale > 1.0001f &&
                          p.neg_v_ctx != nullptr && p.neg_a_ctx != nullptr && p.neg_l_txt > 0);
    std::vector<float> v_ts(static_cast<size_t>(Lv));
    std::vector<float> a_ts(static_cast<size_t>(La));
    std::vector<float> v_vel(static_cast<size_t>(Lv) * 128);
    std::vector<float> a_vel(static_cast<size_t>(La) * 128);
    std::vector<float> v_vel_neg, a_vel_neg;
    if (use_cfg) {
        v_vel_neg.resize(static_cast<size_t>(Lv) * 128);
        a_vel_neg.resize(static_cast<size_t>(La) * 128);
    }

    auto euler_update = [](float* sample, const float* vel, const float* clean,
                           const float* mask, int L, float sigma, float sigma_next) {
        const float dt = sigma_next - sigma;
        for (int i = 0; i < L; ++i) {
            const float m = mask[i];
            const float om = 1.0f - m;
            const float t_tok = sigma * m;
            float* s_row = sample + static_cast<size_t>(i) * 128;
            const float* v_row = vel + static_cast<size_t>(i) * 128;
            const float* c_row = clean + static_cast<size_t>(i) * 128;
            for (int d = 0; d < 128; ++d) {
                const float sf = round_bf16_f32(s_row[d]);
                const float vf = round_bf16_f32(v_row[d]);
                const float cf = round_bf16_f32(c_row[d]);
                const float x0 = round_bf16_f32(sf - vf * t_tok);
                const float x0_post = x0 * m + cf * om;
                const float v_eff = (sf - x0_post) / sigma;
                s_row[d] = round_bf16_f32(sf + v_eff * dt);
            }
        }
    };

    auto euler_update_cfg = [](float* sample, const float* vel_c, const float* vel_u,
                               const float* clean, const float* mask, int L,
                               float sigma, float sigma_next, float cfg_scale, float cfg_rescale) {
        const float dt = sigma_next - sigma;
        const float g  = cfg_scale - 1.0f;
        const size_t total = static_cast<size_t>(L) * 128u;
        std::vector<float> x0_c(total);
        std::vector<float> x0_p(total);

        double sum_c = 0.0, sum_p = 0.0;
        size_t active_n = 0;
        for (int i = 0; i < L; ++i) {
            const float m = mask[i];
            const float t_tok = sigma * m;
            const float* s_row  = sample + static_cast<size_t>(i) * 128;
            const float* vc_row = vel_c  + static_cast<size_t>(i) * 128;
            const float* vu_row = vel_u  + static_cast<size_t>(i) * 128;
            const bool active   = (m > 0.0f);
            for (int d = 0; d < 128; ++d) {
                const size_t idx = static_cast<size_t>(i) * 128 + d;
                const float sf   = round_bf16_f32(s_row[d]);
                const float vfc  = round_bf16_f32(vc_row[d]);
                const float vfu  = round_bf16_f32(vu_row[d]);
                const float xc   = round_bf16_f32(sf - vfc * t_tok);
                const float xu   = round_bf16_f32(sf - vfu * t_tok);
                const float xp   = xc + g * (xc - xu);
                x0_c[idx] = xc;
                x0_p[idx] = xp;
                if (active) {
                    sum_c += static_cast<double>(xc);
                    sum_p += static_cast<double>(xp);
                    ++active_n;
                }
            }
        }

        float rescale_factor = 1.0f;
        if (cfg_rescale > 0.0f && active_n > 1u) {
            const double mean_c = sum_c / static_cast<double>(active_n);
            const double mean_p = sum_p / static_cast<double>(active_n);
            double var_c = 0.0, var_p = 0.0;
            for (int i = 0; i < L; ++i) {
                if (mask[i] <= 0.0f) continue;
                for (int d = 0; d < 128; ++d) {
                    const size_t idx = static_cast<size_t>(i) * 128 + d;
                    const double dc = static_cast<double>(x0_c[idx]) - mean_c;
                    const double dp = static_cast<double>(x0_p[idx]) - mean_p;
                    var_c += dc * dc;
                    var_p += dp * dp;
                }
            }
            const double denom = static_cast<double>(active_n - 1u);
            const double std_c = std::sqrt(var_c / denom);
            const double std_p = std::sqrt(var_p / denom);
            if (std_p > 1e-8) {
                const double r = static_cast<double>(cfg_rescale);
                rescale_factor = static_cast<float>(r * (std_c / std_p) + (1.0 - r));
            }
        }

        for (int i = 0; i < L; ++i) {
            const float m = mask[i];
            const float om = 1.0f - m;
            float* s_row = sample + static_cast<size_t>(i) * 128;
            const float* c_row = clean + static_cast<size_t>(i) * 128;
            const float rf = (m > 0.0f) ? rescale_factor : 1.0f;
            for (int d = 0; d < 128; ++d) {
                const size_t idx = static_cast<size_t>(i) * 128 + d;
                const float sf = round_bf16_f32(s_row[d]);
                const float cf = round_bf16_f32(c_row[d]);
                const float x0 = round_bf16_f32(x0_p[idx] * rf);
                const float x0_post = x0 * m + cf * om;
                const float v_eff = (sf - x0_post) / sigma;
                s_row[d] = round_bf16_f32(sf + v_eff * dt);
            }
        }
    };

    for (int s = 0; s < p.num_steps; ++s) {
        const float sig      = p.sigmas[s];
        const float sig_next = p.sigmas[s + 1];
        for (int i = 0; i < Lv; ++i) v_ts[static_cast<size_t>(i)] = p.v_mask[i] * sig;
        for (int i = 0; i < La; ++i) a_ts[static_cast<size_t>(i)] = p.a_mask[i] * sig;

        Ltx25StepParams sp{};
        sp.v_lat            = p.v_lat;
        sp.v_timesteps      = v_ts.data();
        sp.v_sigma          = sig;
        sp.l_vid            = Lv;
        sp.first_frame_toks = p.first_frame_toks;
        sp.v_cos            = p.v_cos;
        sp.v_sin            = p.v_sin;
        sp.v_cross_cos      = p.v_cross_cos;
        sp.v_cross_sin      = p.v_cross_sin;
        sp.v_ctx            = p.v_ctx;
        sp.l_txt            = p.l_txt;
        sp.a_lat            = p.a_lat;
        sp.a_timesteps      = a_ts.data();
        sp.a_sigma          = sig;
        sp.l_aud            = La;
        sp.a_cos            = p.a_cos;
        sp.a_sin            = p.a_sin;
        sp.a_cross_cos      = p.a_cross_cos;
        sp.a_cross_sin      = p.a_cross_sin;
        sp.a_ctx            = p.a_ctx;
        sp.out_v_vel        = v_vel.data();
        sp.out_a_vel        = a_vel.data();
        sp.prompt_cache_id  = p.prompt_cache_id;

        if (!dit_step(sp, out_err)) return false;

        if (use_cfg) {
            Ltx25StepParams sp_neg = sp;
            sp_neg.v_ctx           = p.neg_v_ctx;
            sp_neg.a_ctx           = p.neg_a_ctx;
            sp_neg.l_txt           = p.neg_l_txt;
            sp_neg.out_v_vel       = v_vel_neg.data();
            sp_neg.out_a_vel       = a_vel_neg.data();
            sp_neg.prompt_cache_id = p.prompt_cache_id ^ 0x9E3779B97F4A7C15ULL;
            if (!dit_step(sp_neg, out_err)) return false;

            euler_update_cfg(p.v_lat, v_vel.data(), v_vel_neg.data(), p.v_clean, p.v_mask,
                             Lv, sig, sig_next, p.cfg_scale, p.cfg_rescale);
            euler_update_cfg(p.a_lat, a_vel.data(), a_vel_neg.data(), p.a_clean, p.a_mask,
                             La, sig, sig_next, p.cfg_scale, p.cfg_rescale);
        } else {
            euler_update(p.v_lat, v_vel.data(), p.v_clean, p.v_mask, Lv, sig, sig_next);
            euler_update(p.a_lat, a_vel.data(), p.a_clean, p.a_mask, La, sig, sig_next);
        }
    }
    return true;
}

bool Ltx25Pipeline::upsample_video_latent(const float* in_ncthw, int32_t T, int32_t H, int32_t W,
                                          float* out_ncthw, std::string* out_err) {
    if (!up_be_ || up_cir_.ir.ops.empty()) {
        if (out_err) *out_err = "LTX-2.5 Upsampler not loaded";
        return false;
    }

    const int L_in = T * H * W;
    std::vector<float> x_tok(static_cast<size_t>(L_in) * 128);
    ncthw_to_tokens(in_ncthw, 128, T, H, W, x_tok.data());

    const bool has_stats = (vae_mean_.size() == 128u && vae_std_.size() == 128u);
    std::unordered_map<std::string, std::vector<float>> in_slots, out_slots;
    in_slots["inputs"]     = std::move(x_tok);
    in_slots["vae_mean"]   = has_stats ? vae_mean_ : std::vector<float>(128, 0.0f);
    in_slots["vae_std"]    = has_stats ? vae_std_  : std::vector<float>(128, 1.0f);
    in_slots["__grid_thw"] = {static_cast<float>(T), static_cast<float>(H), static_cast<float>(W)};
    const int n_ops = static_cast<int>(up_cir_.ir.ops.size());
    if (!up_be_->execute_subgraph(up_cir_, 0, n_ops, {}, 0, in_slots, out_slots)) {
        if (out_err) *out_err = "LTX-2.5 Upsampler execute_subgraph failed";
        return false;
    }
    auto it = out_slots.find("logits");
    const int L_out = T * (H * 2) * (W * 2);
    if (it == out_slots.end() || it->second.size() != static_cast<size_t>(L_out) * 128) {
        if (out_err) *out_err = "LTX-2.5 Upsampler output size mismatch";
        return false;
    }

    tokens_to_ncthw(it->second.data(), 128, T, H * 2, W * 2, out_ncthw);
    return true;
}

bool Ltx25Pipeline::decode_video_vae(const float* in_ncthw, int32_t T, int32_t H, int32_t W,
                                     float* out_rgb_fhwc, std::string* out_err) {
    if (!vae_be_ || vae_cir_.ir.ops.empty()) {
        if (out_err) *out_err = "LTX-2.5 Video VAE not loaded";
        return false;
    }

    const int out_F = 8 * (T - 1) + 1;
    const int out_H = H * 32;
    const int out_W = W * 32;
    const size_t frame_elems = static_cast<size_t>(out_H) * static_cast<size_t>(out_W) * 3;
    const int n_ops = static_cast<int>(vae_cir_.ir.ops.size());

    auto decode_chunk = [&](int t0, int t1, std::vector<float>& out_rgb) -> bool {
        const int sub_T = t1 - t0;
        std::vector<float> sub_tok(static_cast<size_t>(sub_T) * H * W * 128);
        for (int t = 0; t < sub_T; ++t) {
            for (int ih = 0; ih < H; ++ih) {
                for (int iw = 0; iw < W; ++iw) {
                    const int tok = (t * H + ih) * W + iw;
                    float* dst = sub_tok.data() + static_cast<size_t>(tok) * 128;
                    for (int c = 0; c < 128; ++c) {
                        dst[c] = in_ncthw[((static_cast<size_t>(c) * T + (t0 + t)) * H + ih) * W + iw];
                    }
                }
            }
        }
        std::unordered_map<std::string, std::vector<float>> in_slots, out_slots;
        in_slots["inputs"]     = std::move(sub_tok);
        in_slots["__grid_thw"] = {static_cast<float>(sub_T), static_cast<float>(H), static_cast<float>(W)};
        if (!vae_be_->execute_subgraph(vae_cir_, 0, n_ops, {}, 0, in_slots, out_slots)) {
            if (out_err) *out_err = "LTX-2.5 Video VAE execute_subgraph failed";
            return false;
        }
        auto it = out_slots.find("logits");
        const int sub_F = 8 * (sub_T - 1) + 1;
        if (it == out_slots.end() || it->second.size() != static_cast<size_t>(sub_F) * frame_elems) {
            if (out_err) *out_err = "LTX-2.5 Video VAE output size mismatch";
            return false;
        }
        out_rgb = std::move(it->second);
        return true;
    };

    if (T <= 10) {
        std::vector<float> rgb;
        if (!decode_chunk(0, T, rgb)) return false;
        std::memcpy(out_rgb_fhwc, rgb.data(), static_cast<size_t>(out_F) * frame_elems * sizeof(float));
        return true;
    }

    // Exact LTX-2.5 TileSizeConfig.default() temporal tiling (tile_T=10, overlap=3)
    std::vector<float> accum(static_cast<size_t>(out_F) * frame_elems, 0.0f);
    std::vector<float> wsum(static_cast<size_t>(out_F), 0.0f);
    const int tile_t = 10;
    const int ov_t   = 3;
    const int step_t = tile_t - ov_t;
    for (int t0 = 0; t0 < T; t0 += step_t) {
        int t1 = std::min(T, t0 + tile_t);
        if (t1 == T && t1 - t0 < 4 && t0 > 0) t0 = std::max(0, T - tile_t);
        std::vector<float> rgb;
        if (!decode_chunk(t0, t1, rgb)) return false;
        const int sub_F  = 8 * ((t1 - t0) - 1) + 1;
        const int dst_f0 = t0 * 8;
        const int fade_l = (t0 > 0) ? (1 + (ov_t - 1) * 8) : 0;
        const int fade_r = (t1 < T) ? (ov_t * 8) : 0;

        for (int fi = 0; fi < sub_F; ++fi) {
            const int gf = dst_f0 + fi;
            if (gf < 0 || gf >= out_F) continue;
            float wt = 1.0f;
            if (fade_l > 0 && fi < fade_l) wt = std::min(wt, static_cast<float>(fi + 1) / static_cast<float>(fade_l + 1));
            if (fade_r > 0 && fi >= sub_F - fade_r) wt = std::min(wt, static_cast<float>(sub_F - fi) / static_cast<float>(fade_r + 1));
            float* dp = accum.data() + static_cast<size_t>(gf) * frame_elems;
            const float* sp = rgb.data() + static_cast<size_t>(fi) * frame_elems;
            for (size_t k = 0; k < frame_elems; ++k) dp[k] += wt * sp[k];
            wsum[static_cast<size_t>(gf)] += wt;
        }
        if (t1 >= T) break;
    }
    for (int gf = 0; gf < out_F; ++gf) {
        const float inv = (wsum[static_cast<size_t>(gf)] > 0.0f) ? (1.0f / wsum[static_cast<size_t>(gf)]) : 1.0f;
        float* dp = out_rgb_fhwc + static_cast<size_t>(gf) * frame_elems;
        const float* sp = accum.data() + static_cast<size_t>(gf) * frame_elems;
        for (size_t k = 0; k < frame_elems; ++k) dp[k] = sp[k] * inv;
    }
    return true;
}

bool Ltx25Pipeline::run_connectors(const float* v_feat_in, const float* a_feat_in,
                                   int32_t seq_len,
                                   float* out_v_ctx, float* out_a_ctx,
                                   std::string* out_err) {
    if (!dit_be_ || !has_vconn_ || !has_aconn_) {
        if (out_err) *out_err = "LTX-2.5 connectors not loaded";
        return false;
    }
    {
        std::vector<float> rcos, rsin;
        compute_connector_1d_split_rope(seq_len, 4096, 32, rcos, rsin);
        std::unordered_map<std::string, std::vector<float>> in_slots, out_slots;
        in_slots["inputs"]   = std::vector<float>(v_feat_in, v_feat_in + static_cast<size_t>(seq_len) * 4096);
        in_slots["rope_cos"] = std::move(rcos);
        in_slots["rope_sin"] = std::move(rsin);
        if (!dit_be_->execute_subgraph(vconn_cir_, 0, static_cast<int>(vconn_cir_.ir.ops.size()),
                                       {}, 0, in_slots, out_slots)) {
            if (out_err) *out_err = "Video connector execute_subgraph failed";
            return false;
        }
        std::memcpy(out_v_ctx, out_slots["logits"].data(), static_cast<size_t>(seq_len) * 4096 * sizeof(float));
    }
    {
        std::vector<float> rcos, rsin;
        compute_connector_1d_split_rope(seq_len, 2048, 32, rcos, rsin);
        std::unordered_map<std::string, std::vector<float>> in_slots, out_slots;
        in_slots["inputs"]   = std::vector<float>(a_feat_in, a_feat_in + static_cast<size_t>(seq_len) * 2048);
        in_slots["rope_cos"] = std::move(rcos);
        in_slots["rope_sin"] = std::move(rsin);
        if (!dit_be_->execute_subgraph(aconn_cir_, 0, static_cast<int>(aconn_cir_.ir.ops.size()),
                                       {}, 0, in_slots, out_slots)) {
            if (out_err) *out_err = "Audio connector execute_subgraph failed";
            return false;
        }
        std::memcpy(out_a_ctx, out_slots["logits"].data(), static_cast<size_t>(seq_len) * 2048 * sizeof(float));
    }
    return true;
}

bool Ltx25Pipeline::write_rgb_f32_mp4(const float*       rgb_fhwc,
                                      int                F,
                                      int                H,
                                      int                W,
                                      float              fps,
                                      const std::string& out_mp4,
                                      std::string*       out_err) {
    namespace fs = std::filesystem;
    if (fs::path(out_mp4).has_parent_path()) {
        fs::create_directories(fs::path(out_mp4).parent_path());
    }
    const std::string tmp_mp4 = out_mp4 + ".tmp.mp4";
    char cmd[1024];
    std::snprintf(
        cmd, sizeof(cmd),
        "ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s %dx%d -r %.4f -i - "
        "-c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p -movflags +faststart '%s'",
        W, H, fps, tmp_mp4.c_str());

    FILE* pipe = ::popen(cmd, "w");
    if (!pipe) {
        if (out_err) *out_err = "Failed to spawn ffmpeg";
        return false;
    }

    const size_t frame_elems = static_cast<size_t>(H) * W * 3;
    std::vector<uint8_t> u8_frame(frame_elems);
    for (int f = 0; f < F; ++f) {
        const float* src = rgb_fhwc + static_cast<size_t>(f) * frame_elems;
        for (size_t i = 0; i < frame_elems; ++i) {
            float v = src[i] * 255.0f;
            if (v < 0.0f) v = 0.0f;
            if (v > 255.0f) v = 255.0f;
            u8_frame[i] = static_cast<uint8_t>(std::lround(v));
        }
        if (std::fwrite(u8_frame.data(), 1, frame_elems, pipe) != frame_elems) {
            ::pclose(pipe);
            if (out_err) *out_err = "ffmpeg pipe write failed";
            return false;
        }
    }
    int rc = ::pclose(pipe);
    if (rc != 0) {
        if (out_err) *out_err = "ffmpeg exited with status " + std::to_string(rc);
        return false;
    }
    std::error_code ec;
    fs::rename(tmp_mp4, out_mp4, ec);
    if (ec) {
        if (out_err) *out_err = "Failed to rename tmp mp4: " + ec.message();
        return false;
    }
    return true;
}

bool Ltx25Pipeline::generate_clip(const Ltx25ClipConfig&    cfg,
                                  const std::vector<float>* carry_v_s1_ncthw,
                                  int                       carry_v_frames,
                                  const std::vector<float>* carry_a_s1_nctm,
                                  int                       carry_a_frames,
                                  const std::vector<float>* carry_v_s2_ncthw,
                                  const std::vector<float>* carry_a_s2_nctm,
                                  Ltx25ClipOutput&          out,
                                  std::string*              out_err) {
    if (!dit_be_) {
        if (out_err) *out_err = "Ltx25Pipeline DiT not initialized";
        return false;
    }

    const auto t_all0 = std::chrono::steady_clock::now();
    out = Ltx25ClipOutput{};
    const bool two_stage = cfg.two_stage && has_up_;
    const int s1_w_px = two_stage ? (cfg.width / 2) : cfg.width;
    const int s1_h_px = two_stage ? (cfg.height / 2) : cfg.height;
    const int T_lat   = (cfg.num_frames - 1) / 8 + 1;
    const int H1      = s1_h_px / 32;
    const int W1      = s1_w_px / 32;
    const int L_v1    = T_lat * H1 * W1;
    const int T_aud   = audio_latent_frames_for_duration(static_cast<double>(cfg.num_frames) / static_cast<double>(cfg.fps));

    std::vector<float> v_ctx, a_ctx;
    if (!cfg.video_context_f32.empty() && !cfg.audio_context_f32.empty()) {
        if (!read_f32_file(cfg.video_context_f32, v_ctx, out_err)) return false;
        if (!read_f32_file(cfg.audio_context_f32, a_ctx, out_err)) return false;
    } else if (!cfg.prompt.empty() && has_te_) {
        if (!encode_prompt(cfg.prompt, v_ctx, a_ctx, out_err)) return false;
    } else {
        if (out_err) *out_err = "video_context_f32/audio_context_f32 or loaded text_encoder + prompt required";
        return false;
    }
    const int eff_l_txt = static_cast<int>(v_ctx.size() / 4096);
    if (eff_l_txt <= 0 || static_cast<int>(a_ctx.size()) != eff_l_txt * 2048) {
        if (out_err) *out_err = "Invalid video/audio context dimensions";
        return false;
    }

    // Optional Stage 1 negative / unconditional prompt encoding for CFG (Stage 2 stays unguided per LTX-2.5 two-stage pipeline)
    std::vector<float> neg_v_ctx, neg_a_ctx;
    int32_t neg_l_txt = 0;
    const bool use_stage1_cfg = (cfg.cfg_scale > 1.0001f) && has_te_;
    if (use_stage1_cfg) {
        if (!encode_prompt(cfg.negative_prompt, neg_v_ctx, neg_a_ctx, out_err)) return false;
        neg_l_txt = static_cast<int32_t>(neg_v_ctx.size() / 4096);
        if (neg_l_txt <= 0 || static_cast<int>(neg_a_ctx.size()) != neg_l_txt * 2048) {
            if (out_err) *out_err = "Invalid negative video/audio context dimensions";
            return false;
        }
    }

    const uint64_t prompt_tag = prompt_id_++;

    std::vector<float> v1_lat_tok(static_cast<size_t>(L_v1) * 128, 0.0f);
    std::vector<float> v1_clean_tok(static_cast<size_t>(L_v1) * 128, 0.0f);
    std::vector<float> v1_mask(static_cast<size_t>(L_v1), 1.0f);

    std::vector<float> a1_lat_tok(static_cast<size_t>(T_aud) * 128, 0.0f);
    std::vector<float> a1_clean_tok(static_cast<size_t>(T_aud) * 128, 0.0f);
    std::vector<float> a1_mask(static_cast<size_t>(T_aud), 1.0f);

    if (!cfg.stage1_zT_video_ncthw_f32.empty()) {
        std::vector<float> v1_ncthw;
        if (!read_f32_file(cfg.stage1_zT_video_ncthw_f32, v1_ncthw, out_err)) return false;
        if (static_cast<int>(v1_ncthw.size()) != 128 * L_v1) {
            if (out_err) *out_err = "stage1_zT_video_ncthw_f32 size mismatch";
            return false;
        }
        ncthw_to_tokens(v1_ncthw.data(), 128, T_lat, H1, W1, v1_lat_tok.data());
    } else {
        std::mt19937_64 rng(cfg.seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& x : v1_lat_tok) x = nd(rng);
    }

    if (!cfg.stage1_zT_audio_f32.empty()) {
        std::vector<float> a1_nctm;
        if (!read_f32_file(cfg.stage1_zT_audio_f32, a1_nctm, out_err)) return false;
        if (static_cast<int>(a1_nctm.size()) != 8 * T_aud * 16) {
            if (out_err) *out_err = "stage1_zT_audio_f32 size mismatch";
            return false;
        }
        audio_nctm_to_tokens(a1_nctm.data(), 8, T_aud, 16, a1_lat_tok.data());
    } else {
        std::mt19937_64 rng(cfg.seed ^ 0xA0D10ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& x : a1_lat_tok) x = nd(rng);
    }

    if (carry_v_s1_ncthw && !carry_v_s1_ncthw->empty() && carry_v_frames > 0) {
        const int cf = std::min(carry_v_frames, T_lat);
        std::vector<float> c_tok(static_cast<size_t>(cf) * H1 * W1 * 128);
        ncthw_to_tokens(carry_v_s1_ncthw->data(), 128, cf, H1, W1, c_tok.data());
        const int c_n = cf * H1 * W1;
        std::memcpy(v1_clean_tok.data(), c_tok.data(), c_tok.size() * sizeof(float));
        std::memcpy(v1_lat_tok.data(), c_tok.data(), c_tok.size() * sizeof(float));
        for (int i = 0; i < c_n; ++i) v1_mask[static_cast<size_t>(i)] = 0.0f;
    }
    if (carry_a_s1_nctm && !carry_a_s1_nctm->empty() && carry_a_frames > 0) {
        const int ca = std::min(carry_a_frames, T_aud);
        std::vector<float> c_tok(static_cast<size_t>(ca) * 128);
        audio_nctm_to_tokens(carry_a_s1_nctm->data(), 8, ca, 16, c_tok.data());
        std::memcpy(a1_clean_tok.data(), c_tok.data(), c_tok.size() * sizeof(float));
        std::memcpy(a1_lat_tok.data(), c_tok.data(), c_tok.size() * sizeof(float));
        for (int i = 0; i < ca; ++i) a1_mask[static_cast<size_t>(i)] = 0.0f;
    }

    std::vector<float> v1_cos, v1_sin, v1_xcos, v1_xsin, a_cos, a_sin;
    compute_video_split_rope(T_lat, H1, W1, cfg.fps, v1_cos, v1_sin, v1_xcos, v1_xsin);
    compute_audio_split_rope(T_aud, a_cos, a_sin);

    const auto t_s1_0 = std::chrono::steady_clock::now();
    Ltx25LoopParams lp1{};
    lp1.v_lat            = v1_lat_tok.data();
    lp1.v_clean          = v1_clean_tok.data();
    lp1.v_mask           = v1_mask.data();
    lp1.l_vid            = L_v1;
    lp1.first_frame_toks = H1 * W1;
    lp1.v_cos            = v1_cos.data();
    lp1.v_sin            = v1_sin.data();
    lp1.v_cross_cos      = v1_xcos.data();
    lp1.v_cross_sin      = v1_xsin.data();
    lp1.v_ctx            = v_ctx.data();
    lp1.l_txt            = eff_l_txt;
    lp1.a_lat            = a1_lat_tok.data();
    lp1.a_clean          = a1_clean_tok.data();
    lp1.a_mask           = a1_mask.data();
    lp1.l_aud            = T_aud;
    lp1.a_cos            = a_cos.data();
    lp1.a_sin            = a_sin.data();
    lp1.a_cross_cos      = a_cos.data();
    lp1.a_cross_sin      = a_sin.data();
    lp1.a_ctx            = a_ctx.data();
    lp1.sigmas           = kDistilledSigmas;
    lp1.num_steps        = 8;
    lp1.prompt_cache_id  = prompt_tag;
    if (use_stage1_cfg) {
        lp1.neg_v_ctx   = neg_v_ctx.data();
        lp1.neg_a_ctx   = neg_a_ctx.data();
        lp1.neg_l_txt   = neg_l_txt;
        lp1.cfg_scale   = cfg.cfg_scale;
        lp1.cfg_rescale = cfg.cfg_rescale;
    }

    if (!dit_euler_loop(lp1, out_err)) return false;
    const auto t_s1_1 = std::chrono::steady_clock::now();
    out.timings.stage1_sec = std::chrono::duration<double>(t_s1_1 - t_s1_0).count();

    out.s1_video_ncthw.resize(static_cast<size_t>(128) * L_v1);
    tokens_to_ncthw(v1_lat_tok.data(), 128, T_lat, H1, W1, out.s1_video_ncthw.data());
    out.s1_audio_nctm.resize(static_cast<size_t>(8) * T_aud * 16);
    audio_tokens_to_nctm(a1_lat_tok.data(), 8, T_aud, 16, out.s1_audio_nctm.data());

    if (!cfg.out_dir.empty() && cfg.dump_latents) {
        write_f32_file(cfg.out_dir + "/llmoo_stage1_denoised_video_ncthw.f32", out.s1_video_ncthw);
        write_f32_file(cfg.out_dir + "/llmoo_stage1_denoised_audio.f32", out.s1_audio_nctm);
    }
    if (!cfg.out_dir.empty() && cfg.dump_stage1_mp4 && has_vae_) {
        const int F_out = 8 * (T_lat - 1) + 1;
        std::vector<float> s1_rgb(static_cast<size_t>(F_out) * s1_h_px * s1_w_px * 3);
        if (decode_video_vae(out.s1_video_ncthw.data(), T_lat, H1, W1, s1_rgb.data())) {
            write_rgb_f32_mp4(s1_rgb.data(), F_out, s1_h_px, s1_w_px, cfg.fps, cfg.out_dir + "/stage1_llmoo.mp4");
        }
    }

    int final_H = H1;
    int final_W = W1;
    if (two_stage) {
        const auto t_up0 = std::chrono::steady_clock::now();
        final_H = H1 * 2;
        final_W = W1 * 2;
        const int L_v2 = T_lat * final_H * final_W;
        std::vector<float> up_v_ncthw(static_cast<size_t>(128) * L_v2);
        if (!upsample_video_latent(out.s1_video_ncthw.data(), T_lat, H1, W1, up_v_ncthw.data(), out_err)) {
            return false;
        }
        const auto t_up1 = std::chrono::steady_clock::now();
        out.timings.upsample_sec = std::chrono::duration<double>(t_up1 - t_up0).count();

        std::vector<float> v2_clean_tok(static_cast<size_t>(L_v2) * 128);
        ncthw_to_tokens(up_v_ncthw.data(), 128, T_lat, final_H, final_W, v2_clean_tok.data());
        std::vector<float> v2_mask(static_cast<size_t>(L_v2), 1.0f);
        std::vector<float> v2_lat_tok(static_cast<size_t>(L_v2) * 128);

        std::vector<float> a2_clean_tok = a1_lat_tok;
        std::vector<float> a2_mask(static_cast<size_t>(T_aud), 1.0f);
        std::vector<float> a2_lat_tok(static_cast<size_t>(T_aud) * 128);

        if (carry_v_s2_ncthw && !carry_v_s2_ncthw->empty() && carry_v_frames > 0) {
            const int cf = std::min(carry_v_frames, T_lat);
            std::vector<float> c_tok(static_cast<size_t>(cf) * final_H * final_W * 128);
            ncthw_to_tokens(carry_v_s2_ncthw->data(), 128, cf, final_H, final_W, c_tok.data());
            const int c_n = cf * final_H * final_W;
            std::memcpy(v2_clean_tok.data(), c_tok.data(), c_tok.size() * sizeof(float));
            for (int i = 0; i < c_n; ++i) v2_mask[static_cast<size_t>(i)] = 0.0f;
        }
        if (carry_a_s2_nctm && !carry_a_s2_nctm->empty() && carry_a_frames > 0) {
            const int ca = std::min(carry_a_frames, T_aud);
            std::vector<float> c_tok(static_cast<size_t>(ca) * 128);
            audio_nctm_to_tokens(carry_a_s2_nctm->data(), 8, ca, 16, c_tok.data());
            std::memcpy(a2_clean_tok.data(), c_tok.data(), c_tok.size() * sizeof(float));
            for (int i = 0; i < ca; ++i) a2_mask[static_cast<size_t>(i)] = 0.0f;
        }

        const float s2_sig0 = kStage2DistilledSigmas[0];
        if (!cfg.stage2_eps_video_ncthw_f32.empty()) {
            std::vector<float> v2_eps_ncthw;
            if (!read_f32_file(cfg.stage2_eps_video_ncthw_f32, v2_eps_ncthw, out_err)) return false;
            std::vector<float> v2_eps_tok(static_cast<size_t>(L_v2) * 128);
            ncthw_to_tokens(v2_eps_ncthw.data(), 128, T_lat, final_H, final_W, v2_eps_tok.data());
            for (int i = 0; i < L_v2; ++i) {
                const float sc = v2_mask[static_cast<size_t>(i)] * s2_sig0;
                const float om = 1.0f - sc;
                for (int d = 0; d < 128; ++d) {
                    const size_t idx = static_cast<size_t>(i) * 128 + d;
                    v2_lat_tok[idx] = om * v2_clean_tok[idx] + sc * v2_eps_tok[idx];
                }
            }
        } else if (!cfg.stage2_zT_video_ncthw_f32.empty()) {
            std::vector<float> v2_z_ncthw;
            if (!read_f32_file(cfg.stage2_zT_video_ncthw_f32, v2_z_ncthw, out_err)) return false;
            ncthw_to_tokens(v2_z_ncthw.data(), 128, T_lat, final_H, final_W, v2_lat_tok.data());
        } else {
            std::mt19937_64 rng(cfg.seed + 20000);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (int i = 0; i < L_v2; ++i) {
                const float sc = v2_mask[static_cast<size_t>(i)] * s2_sig0;
                const float om = 1.0f - sc;
                for (int d = 0; d < 128; ++d) {
                    const size_t idx = static_cast<size_t>(i) * 128 + d;
                    v2_lat_tok[idx] = om * v2_clean_tok[idx] + sc * nd(rng);
                }
            }
        }
        if (!cfg.stage2_eps_audio_f32.empty()) {
            std::vector<float> a2_eps_nctm;
            if (!read_f32_file(cfg.stage2_eps_audio_f32, a2_eps_nctm, out_err)) return false;
            std::vector<float> a2_eps_tok(static_cast<size_t>(T_aud) * 128);
            audio_nctm_to_tokens(a2_eps_nctm.data(), 8, T_aud, 16, a2_eps_tok.data());
            for (int i = 0; i < T_aud; ++i) {
                const float sc = a2_mask[static_cast<size_t>(i)] * s2_sig0;
                const float om = 1.0f - sc;
                for (int d = 0; d < 128; ++d) {
                    const size_t idx = static_cast<size_t>(i) * 128 + d;
                    a2_lat_tok[idx] = om * a2_clean_tok[idx] + sc * a2_eps_tok[idx];
                }
            }
        } else if (!cfg.stage2_zT_audio_f32.empty()) {
            std::vector<float> a2_z_nctm;
            if (!read_f32_file(cfg.stage2_zT_audio_f32, a2_z_nctm, out_err)) return false;
            audio_nctm_to_tokens(a2_z_nctm.data(), 8, T_aud, 16, a2_lat_tok.data());
        } else {
            std::mt19937_64 rng((cfg.seed + 20000) ^ 0xA0D10ULL);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (int i = 0; i < T_aud; ++i) {
                const float sc = a2_mask[static_cast<size_t>(i)] * s2_sig0;
                const float om = 1.0f - sc;
                for (int d = 0; d < 128; ++d) {
                    const size_t idx = static_cast<size_t>(i) * 128 + d;
                    a2_lat_tok[idx] = om * a2_clean_tok[idx] + sc * nd(rng);
                }
            }
        }

        std::vector<float> v2_cos, v2_sin, v2_xcos, v2_xsin;
        compute_video_split_rope(T_lat, final_H, final_W, cfg.fps, v2_cos, v2_sin, v2_xcos, v2_xsin);

        const auto t_s2_0 = std::chrono::steady_clock::now();
        Ltx25LoopParams lp2{};
        lp2.v_lat            = v2_lat_tok.data();
        lp2.v_clean          = v2_clean_tok.data();
        lp2.v_mask           = v2_mask.data();
        lp2.l_vid            = L_v2;
        lp2.first_frame_toks = final_H * final_W;
        lp2.v_cos            = v2_cos.data();
        lp2.v_sin            = v2_sin.data();
        lp2.v_cross_cos      = v2_xcos.data();
        lp2.v_cross_sin      = v2_xsin.data();
        lp2.v_ctx            = v_ctx.data();
        lp2.l_txt            = eff_l_txt;
        lp2.a_lat            = a2_lat_tok.data();
        lp2.a_clean          = a2_clean_tok.data();
        lp2.a_mask           = a2_mask.data();
        lp2.l_aud            = T_aud;
        lp2.a_cos            = a_cos.data();
        lp2.a_sin            = a_sin.data();
        lp2.a_cross_cos      = a_cos.data();
        lp2.a_cross_sin      = a_sin.data();
        lp2.a_ctx            = a_ctx.data();
        lp2.sigmas           = kStage2DistilledSigmas;
        lp2.num_steps        = 3;
        lp2.prompt_cache_id  = prompt_tag;

        if (!dit_euler_loop(lp2, out_err)) return false;
        const auto t_s2_1 = std::chrono::steady_clock::now();
        out.timings.stage2_sec = std::chrono::duration<double>(t_s2_1 - t_s2_0).count();

        out.final_video_ncthw.resize(static_cast<size_t>(128) * L_v2);
        tokens_to_ncthw(v2_lat_tok.data(), 128, T_lat, final_H, final_W, out.final_video_ncthw.data());
        out.final_audio_nctm.resize(static_cast<size_t>(8) * T_aud * 16);
        audio_tokens_to_nctm(a2_lat_tok.data(), 8, T_aud, 16, out.final_audio_nctm.data());
    } else {
        out.final_video_ncthw = out.s1_video_ncthw;
        out.final_audio_nctm  = out.s1_audio_nctm;
    }

    if (!cfg.out_dir.empty() && cfg.dump_latents) {
        write_f32_file(cfg.out_dir + "/llmoo_final_denoised_video_ncthw.f32", out.final_video_ncthw);
        write_f32_file(cfg.out_dir + "/llmoo_final_denoised_audio.f32", out.final_audio_nctm);
    }

    if (has_vae_) {
        const auto t_v0 = std::chrono::steady_clock::now();
        out.num_frames = 8 * (T_lat - 1) + 1;
        out.height     = final_H * 32;
        out.width      = final_W * 32;
        out.rgb_fhwc.resize(static_cast<size_t>(out.num_frames) * out.height * out.width * 3);
        if (!decode_video_vae(out.final_video_ncthw.data(), T_lat, final_H, final_W,
                              out.rgb_fhwc.data(), out_err)) {
            return false;
        }
        const auto t_v1 = std::chrono::steady_clock::now();
        out.timings.vae_decode_sec = std::chrono::duration<double>(t_v1 - t_v0).count();

        if (!cfg.out_mp4.empty()) {
            const auto t_e0 = std::chrono::steady_clock::now();
            if (!write_rgb_f32_mp4(out.rgb_fhwc.data(), out.num_frames, out.height, out.width, cfg.fps, cfg.out_mp4, out_err)) {
                return false;
            }
            const auto t_e1 = std::chrono::steady_clock::now();
            out.timings.encode_mp4_sec = std::chrono::duration<double>(t_e1 - t_e0).count();
        }
    }

    const auto t_all1 = std::chrono::steady_clock::now();
    out.timings.total_sec = std::chrono::duration<double>(t_all1 - t_all0).count();
    return true;
}

bool Ltx25Pipeline::generate_chain(const std::vector<Ltx25ClipConfig>& clips,
                                   int                                 carry_video_px,
                                   int                                 blend_frames,
                                   const std::string&                  combined_mp4_path,
                                   std::vector<Ltx25ClipTimings>&      out_timings,
                                   std::string*                        out_err) {
    out_timings.clear();
    if (clips.empty()) return true;

    const int carry_v_lat = (carry_video_px > 0) ? ((carry_video_px - 1) / 8 + 1) : 0;
    const int carry_a_lat = (carry_video_px > 0)
                                ? audio_latent_frames_for_duration(static_cast<double>(carry_video_px) / clips[0].fps)
                                : 0;

    std::vector<float> cv1, ca1, cv2, ca2;
    std::vector<float> stitched_rgb;
    int stitched_frames = 0;
    int out_H = 0, out_W = 0;

    for (size_t i = 0; i < clips.size(); ++i) {
        const auto& c = clips[i];
        Ltx25ClipOutput res;
        const bool has_carry = (i > 0 && carry_v_lat > 0);
        std::fprintf(stderr, "[llmoo-ltx25] Chain [%zu/%zu] %s (carry=%df, %dx%dx%df)...\n",
                     i + 1, clips.size(), c.clip_name.c_str(),
                     has_carry ? carry_video_px : 0, c.width, c.height, c.num_frames);

        if (!generate_clip(c,
                           has_carry ? &cv1 : nullptr, has_carry ? carry_v_lat : 0,
                           has_carry ? &ca1 : nullptr, has_carry ? carry_a_lat : 0,
                           has_carry ? &cv2 : nullptr,
                           has_carry ? &ca2 : nullptr,
                           res, out_err)) {
            return false;
        }
        out_timings.push_back(res.timings);
        std::fprintf(stderr,
                     "  -> DONE %s in %.2fs [s1=%.2fs up=%.2fs s2=%.2fs vae=%.2fs enc=%.2fs]\n",
                     c.clip_name.c_str(), res.timings.total_sec,
                     res.timings.stage1_sec, res.timings.upsample_sec,
                     res.timings.stage2_sec, res.timings.vae_decode_sec,
                     res.timings.encode_mp4_sec);

        const int T_lat = (c.num_frames - 1) / 8 + 1;
        const bool two_stage = c.two_stage && has_up_;
        const int H1 = (two_stage ? c.height / 2 : c.height) / 32;
        const int W1 = (two_stage ? c.width / 2 : c.width) / 32;
        const int H2 = (two_stage ? H1 * 2 : H1);
        const int W2 = (two_stage ? W1 * 2 : W1);
        const int T_aud = audio_latent_frames_for_duration(static_cast<double>(c.num_frames) / static_cast<double>(c.fps));
        if (carry_v_lat > 0) {
            cv1 = slice_video_tail_ncthw(res.s1_video_ncthw, 128, T_lat, H1, W1, carry_v_lat);
            ca1 = slice_audio_tail_nctm(res.s1_audio_nctm, 8, T_aud, 16, carry_a_lat);
            cv2 = slice_video_tail_ncthw(res.final_video_ncthw, 128, T_lat, H2, W2, carry_v_lat);
            ca2 = slice_audio_tail_nctm(res.final_audio_nctm, 8, T_aud, 16, carry_a_lat);
        }

        if (!res.rgb_fhwc.empty()) {
            out_H = res.height;
            out_W = res.width;
            const size_t frame_elems = static_cast<size_t>(out_H) * out_W * 3;
            if (i == 0) {
                stitched_rgb = res.rgb_fhwc;
                stitched_frames = res.num_frames;
            } else {
                const int b = std::min({blend_frames, carry_video_px, stitched_frames});
                if (b > 0) {
                    float* prev_tail = stitched_rgb.data() + static_cast<size_t>(stitched_frames - b) * frame_elems;
                    const float* cur_ov = res.rgb_fhwc.data() + static_cast<size_t>(carry_video_px - b) * frame_elems;
                    crossfade_video_overlap_inplace(prev_tail, cur_ov, b, out_H, out_W);
                }
                const int keep_start = std::min(carry_video_px, res.num_frames);
                const int keep_n = res.num_frames - keep_start;
                if (keep_n > 0) {
                    const size_t old_sz = stitched_rgb.size();
                    stitched_rgb.resize(old_sz + static_cast<size_t>(keep_n) * frame_elems);
                    std::memcpy(stitched_rgb.data() + old_sz,
                                res.rgb_fhwc.data() + static_cast<size_t>(keep_start) * frame_elems,
                                static_cast<size_t>(keep_n) * frame_elems * sizeof(float));
                    stitched_frames += keep_n;
                }
            }
        }
    }

    if (!combined_mp4_path.empty() && stitched_frames > 0) {
        if (!write_rgb_f32_mp4(stitched_rgb.data(), stitched_frames, out_H, out_W, clips[0].fps, combined_mp4_path, out_err)) {
            return false;
        }
        std::fprintf(stderr, "[llmoo-ltx25] Wrote combined %zu-clip continuous video: %s (%d frames)\n",
                     clips.size(), combined_mp4_path.c_str(), stitched_frames);
    }
    return true;
}

} // namespace llmoo
